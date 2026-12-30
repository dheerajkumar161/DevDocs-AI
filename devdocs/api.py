import io
import json
import logging
import tempfile
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from . import __version__
from .chat import ChatService
from .config import Settings
from .history import History
from .index import DocumentIndex, Mode
from .llm import LLMError, OllamaClient
from .loaders import IMAGES, SUPPORTED
from .models import OnnxEmbedder, OnnxReranker
from .ocr import Ocr
from .pdf import render_page

log = logging.getLogger("devdocs")
STATIC = Path(__file__).parent / "static"


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = Field(default=None, max_length=64)
    documents: list[str] | None = Field(default=None, description="Search only these documents")


class Feedback(BaseModel):
    value: Literal[-1, 0, 1]


def build_service(settings: Settings) -> ChatService:
    ocr = Ocr() if settings.ocr else None
    index = DocumentIndex(settings, OnnxEmbedder(settings), OnnxReranker(settings), ocr)
    # First run only, so documents the user removes later stay removed.
    marker = settings.data_dir / "initial-sync-done"
    if not marker.exists() and settings.docs_dir.is_dir():

        def initial_sync() -> None:
            results = index.sync(settings.docs_dir)
            log.info("Indexed %s: %s", settings.docs_dir, results)
            if not any(status.startswith("failed") for status in results.values()):
                marker.touch()

        threading.Thread(target=initial_sync, daemon=True).start()
    history = History(settings.data_dir / "history.sqlite3")
    return ChatService(settings, index, OllamaClient(settings), history)


def create_app(settings: Settings | None = None, service: ChatService | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.chat = service or await run_in_threadpool(build_service, settings)
        yield
        await app.state.chat.llm.close()
        if app.state.chat.index.ocr:
            app.state.chat.index.ocr.stop()

    app = FastAPI(title="DevDocs AI", version=__version__, lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def chat() -> ChatService:
        return app.state.chat

    def require_writable() -> None:
        if settings.read_only:
            raise HTTPException(403, "This server is read-only")

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    async def health():
        """Cheap readiness check: never runs the language model."""
        try:
            model, error = await chat().llm.model(), None
            if model not in await chat().llm.models():
                error = f"Model '{model}' is missing. Run: ollama pull {model}"
        except LLMError as exc:
            model, error = None, str(exc)
        return {
            "status": "degraded" if error else "healthy",
            "llm_model": model,
            "llm_error": error,
            "embedding_model": settings.embed_model,
            "chunks": chat().index.chunk_count,
            "indexing": chat().index.progress,
            "read_only": settings.read_only,
        }

    # ---------- chat ----------

    @app.post("/api/chat")
    async def ask(body: ChatRequest):
        """Answer as Server-Sent Events: sources, token..., done (or error)."""

        async def events() -> AsyncIterator[str]:
            try:
                async for event in chat().ask(
                    body.question, body.conversation_id, body.documents
                ):
                    yield f"data: {json.dumps(event)}\n\n"
            except LLMError as exc:
                yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"
            except Exception:
                log.exception("Chat failed")
                yield f"data: {json.dumps({'type': 'error', 'message': 'Internal error'})}\n\n"

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    @app.get("/query/")
    async def query(question: str = Query(min_length=1, max_length=2000)):
        """Non-streaming endpoint, compatible with v1 webhook integrations."""
        text, sources, done = "", [], {}
        try:
            async for event in chat().ask(question):
                if event["type"] == "token":
                    text += event["text"]
                elif event["type"] == "sources":
                    sources = event["sources"]
                else:
                    done = event
        except LLMError as exc:
            raise HTTPException(503, str(exc)) from exc
        return {
            "response": text,
            "question": question,
            "sources_used": len(sources),
            "sources": sources,
            "query_time_seconds": round(done["total_ms"] / 1000, 2),
            "note": "Response based only on provided documentation",
        }

    @app.get("/api/search")
    def search(
        q: str = Query(min_length=1, max_length=2000),
        mode: Mode = "rerank",
        k: int = Query(default=5, ge=1, le=20),
    ):
        """Retrieval only, for inspecting and comparing search strategies."""
        return [c.to_dict() for c in chat().index.search(q, k, mode)]

    # ---------- documents ----------

    @app.get("/api/documents")
    def documents():
        return chat().index.documents()

    @app.post("/api/documents", status_code=201)
    async def upload(file: UploadFile):
        require_writable()
        name = Path((file.filename or "").replace("\\", "/")).name
        if Path(name).suffix.lower() not in SUPPORTED:
            raise HTTPException(415, f"Supported types: {', '.join(sorted(SUPPORTED))}")
        limit = settings.max_upload_mb * 1024 * 1024
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"File is larger than {settings.max_upload_mb} MB")

        def ingest() -> str:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / f"upload{Path(name).suffix.lower()}"
                path.write_bytes(data)
                return chat().index.add(path, name)

        try:
            status = await run_in_threadpool(ingest)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            log.exception("Could not index %s", name)
            raise HTTPException(422, f"Could not read {name}") from exc
        return {"name": name, "status": status}

    @app.delete("/api/documents/{name:path}", status_code=204)
    def delete_document(name: str):
        """Remove a document and the app's copy of it. Files in docs_dir are never touched."""
        require_writable()
        if not chat().index.remove(name):
            raise HTTPException(404, "No such document")

    @app.get("/api/page")
    def page_image(document: str, page: int = Query(default=1, ge=1)):
        """A PDF page or image as PNG, so a citation can be checked against the original."""
        path = chat().index.file(document)
        if path is None or path.suffix not in {".pdf"} | IMAGES:
            raise HTTPException(404, "No page preview for this document")
        if path.suffix == ".pdf":
            try:
                image = render_page(path, page)
            except IndexError as exc:
                raise HTTPException(404, "No such page") from exc
        else:
            with Image.open(path) as original:
                image = ImageOps.exif_transpose(original).convert("RGB")
            image.thumbnail((1400, 1400))
        buffer = io.BytesIO()
        image.save(buffer, "PNG")
        return Response(buffer.getvalue(), media_type="image/png")

    # ---------- history ----------

    @app.get("/api/conversations")
    def conversations():
        return chat().history.conversations()

    @app.get("/api/conversations/{conversation_id}")
    def conversation(conversation_id: str):
        turns = chat().history.turns(conversation_id)
        if not turns:
            raise HTTPException(404, "No such conversation")
        return turns

    @app.get("/api/conversations/{conversation_id}/export")
    def export(conversation_id: str):
        """The conversation as a Markdown file."""
        lines = []
        for turn in conversation(conversation_id):
            lines += [f"## {turn['question']}", "", turn["answer"], ""]
            for number, s in enumerate(turn["sources"], 1):
                where = [s["source"], s["page"] and f"page {s['page']}", s["heading"]]
                lines.append(f"{number}. {', '.join(w for w in where if w)}")
            lines.append("")
        return Response(
            "\n".join(lines),
            media_type="text/markdown",
            headers={"Content-Disposition": 'attachment; filename="devdocs-chat.md"'},
        )

    @app.delete("/api/conversations/{conversation_id}", status_code=204)
    def delete_conversation(conversation_id: str):
        require_writable()
        if not chat().history.delete(conversation_id):
            raise HTTPException(404, "No such conversation")

    @app.post("/api/turns/{turn_id}/feedback", status_code=204)
    def feedback(turn_id: int, body: Feedback):
        if not chat().history.rate(turn_id, body.value):
            raise HTTPException(404, "No such answer")

    @app.get("/api/stats")
    def stats():
        index = chat().index
        return {
            **chat().history.stats(),
            "documents": len(index.documents()),
            "chunks": index.chunk_count,
        }

    return app
