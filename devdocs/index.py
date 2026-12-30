"""Document index: incremental ingestion plus hybrid (dense + BM25) retrieval."""

import hashlib
import json
import re
import shutil
import threading
import unicodedata
from collections.abc import Collection, Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

import chromadb
from llama_index.core.node_parser import SentenceSplitter
from rank_bm25 import BM25Okapi

from .config import Settings
from .loaders import SUPPORTED, Section, load
from .models import Embedder, Reranker
from .ocr import Ocr

Mode = Literal["dense", "bm25", "hybrid", "rerank"]
RRF_K = 60


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    source: str
    page: int | None = None
    heading: str | None = None
    ocr: bool = False
    score: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def searchable(text: str) -> str:
    """Fold maths glyphs and spell out Greek letters, so 'beta1' matches a PDF's '𝛽1'."""
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"[Α-Ωα-ω]", lambda m: unicodedata.name(m[0]).split()[-1].lower(), text)


def tokenize(text: str) -> list[str]:
    """Lowercase words, and also the parts of snake_case and camelCase identifiers."""
    tokens: list[str] = []
    for word in re.findall(r"\w+", searchable(text)):
        tokens.append(word.lower())
        parts = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", word)
        if len(parts) > 1:
            tokens.extend(p.lower() for p in parts)
    return tokens


def reciprocal_rank_fusion(rankings: Iterable[list[str]], k: int = RRF_K) -> dict[str, float]:
    """Merge rankings by position, so incomparable raw scores never need normalising."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
    return dict(sorted(scores.items(), key=lambda kv: -kv[1]))


class DocumentIndex:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        reranker: Reranker,
        ocr: Ocr | None = None,
    ):
        self.settings = settings
        self.embedder = embedder
        self.reranker = reranker
        self.ocr = ocr
        self.progress: dict | None = None  # the file being indexed right now
        self._files = settings.data_dir / "files"
        self._files.mkdir(parents=True, exist_ok=True)
        self._ingesting = threading.Lock()  # one file at a time, without blocking search
        self._splitter = SentenceSplitter(
            chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
        )
        self._lock = threading.RLock()
        client = chromadb.PersistentClient(path=str(settings.data_dir / "chroma"))
        self._collection = client.get_or_create_collection(
            "devdocs", metadata={"hnsw:space": "cosine"}, embedding_function=None
        )
        self._refresh()

    # ---------- ingestion ----------

    def add(self, path: Path, name: str | None = None) -> str:
        """Index one file. Returns 'added', 'updated' or 'unchanged'."""
        name = name or path.name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with self._ingesting:
            current = self._documents.get(name)
            if current and current["sha256"] == digest:
                return "unchanged"
            self.progress = {"name": name, "done": 0, "total": 0}
            try:
                self._ingest(path, name, digest)
            finally:
                self.progress = None
            return "updated" if current else "added"

    def _sections(self, path: Path, digest: str) -> list[Section]:
        """Load a file, reusing earlier OCR results because OCR is slow."""

        def report(done: int, total: int) -> None:
            self.progress = {**(self.progress or {}), "done": done, "total": total}

        cache = self.settings.data_dir / "ocr" / f"{digest}.json"
        if self.ocr and cache.exists():
            return [Section(**s) for s in json.loads(cache.read_text(encoding="utf-8"))]
        sections = load(path, self.ocr, report)
        if any(s.ocr for s in sections):
            cache.parent.mkdir(parents=True, exist_ok=True)
            partial = cache.with_suffix(".tmp")
            partial.write_text(json.dumps([asdict(s) for s in sections]), encoding="utf-8")
            partial.replace(cache)
        return sections

    def _ingest(self, path: Path, name: str, digest: str) -> None:
        ids, texts, metadatas = [], [], []
        seen: set[str] = set()
        for section in self._sections(path, digest):
            for text in self._splitter.split_text(section.text):
                key = " ".join(text.split())
                if key in seen:  # e.g. slides that repeat only a title
                    continue
                seen.add(key)
                meta = {"source": name, "sha256": digest}
                if section.page is not None:
                    meta["page"] = section.page
                if section.heading:
                    meta["heading"] = section.heading
                if section.ocr:
                    meta["ocr"] = True
                ids.append(f"{digest[:16]}:{name}:{len(ids)}")
                texts.append(text)
                metadatas.append(meta)
        if not texts:
            raise ValueError(f"No readable text in {name} even with OCR")

        # Embed and write the new version before removing the old one.
        vectors = self.embedder.documents([searchable(t) for t in texts])
        with self._lock:
            old = self._documents.get(name)
            old_ids = [c.id for c in self._chunks.values() if c.source == name]
            shutil.copyfile(path, self._file(name, digest))
            for i in range(0, len(ids), 1000):
                batch = slice(i, i + 1000)
                self._collection.upsert(
                    ids=ids[batch],
                    documents=texts[batch],
                    embeddings=vectors[batch],
                    metadatas=metadatas[batch],
                )
            self._delete_ids(old_ids)
            self._refresh()
            if old:
                self._discard_file(name, old["sha256"])

    def _file(self, name: str, digest: str) -> Path:
        return self._files / f"{digest}{Path(name).suffix.lower()}"

    def _discard_file(self, name: str, digest: str) -> None:
        """Delete our copy of a file, unless another document has identical contents."""
        if all(d["sha256"] != digest for d in self._documents.values()):
            self._file(name, digest).unlink(missing_ok=True)
            (self.settings.data_dir / "ocr" / f"{digest}.json").unlink(missing_ok=True)

    def file(self, name: str) -> Path | None:
        """The stored copy of an indexed document."""
        info = self._documents.get(name)
        path = self._file(name, info["sha256"]) if info else None
        return path if path and path.exists() else None

    def sync(self, folder: Path) -> dict[str, str]:
        """Index every supported file in a folder; unchanged files are skipped."""
        results: dict[str, str] = {}
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in SUPPORTED:
                name = path.relative_to(folder).as_posix()
                try:
                    results[name] = self.add(path, name)
                except Exception as exc:  # one bad file must not stop the rest
                    results[name] = f"failed: {exc}"
        return results

    def remove(self, name: str) -> bool:
        with self._lock:
            info = self._documents.get(name)
            if not info:
                return False
            self._delete_ids([c.id for c in self._chunks.values() if c.source == name])
            self._refresh()
            self._discard_file(name, info["sha256"])
            return True

    def documents(self) -> list[dict]:
        return [{"name": n, **info} for n, info in sorted(self._documents.items())]

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def _delete_ids(self, ids: list[str]) -> None:
        for i in range(0, len(ids), 1000):
            self._collection.delete(ids=ids[i : i + 1000])

    def _refresh(self) -> None:
        """Rebuild the in-memory chunk map and BM25 index from Chroma."""
        rows = self._collection.get(include=["documents", "metadatas"])
        chunks: dict[str, Chunk] = {}
        documents: dict[str, dict] = {}
        for id_, text, meta in zip(rows["ids"], rows["documents"], rows["metadatas"], strict=True):
            source = meta["source"]
            chunks[id_] = Chunk(
                id_, text, source, meta.get("page"), meta.get("heading"), meta.get("ocr", False)
            )
            info = documents.setdefault(
                source, {"sha256": meta["sha256"], "chunks": 0, "ocr": False}
            )
            info["chunks"] += 1
            info["ocr"] = info["ocr"] or meta.get("ocr", False)
        self._chunks = chunks
        self._documents = documents
        self._ids = list(chunks)
        corpus = [tokenize(c.text) or [""] for c in chunks.values()]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    # ---------- retrieval ----------

    def search(
        self,
        query: str,
        k: int | None = None,
        mode: Mode = "rerank",
        sources: Collection[str] | None = None,
    ) -> list[Chunk]:
        """Find the best chunks, optionally only within the named documents."""
        k = k or self.settings.top_k
        pool = max(k, self.settings.candidates)
        with self._lock:
            allowed = set(self._documents if sources is None else sources) & set(self._documents)
            if not allowed:
                return []
            if mode == "dense":
                scores = self._dense(query, pool, allowed)
            elif mode == "bm25":
                scores = self._keyword(query, pool, allowed)
            else:
                dense = self._dense(query, pool, allowed)
                keyword = self._keyword(query, pool, allowed)
                scores = reciprocal_rank_fusion([list(dense), list(keyword)])
            found = [replace(self._chunks[i], score=s) for i, s in scores.items()]

        if mode == "rerank" and found:
            found = found[:pool]
            ranked = self.reranker.scores(searchable(query), [searchable(c.text) for c in found])
            found = [replace(c, score=s) for c, s in zip(found, ranked, strict=True)]
            found.sort(key=lambda c: -c.score)
        return found[:k]

    def _dense(self, query: str, n: int, allowed: set[str]) -> dict[str, float]:
        result = self._collection.query(
            query_embeddings=[self.embedder.query(searchable(query))],
            n_results=min(n, sum(self._documents[name]["chunks"] for name in allowed)),
            where=None
            if len(allowed) == len(self._documents)
            else {"source": {"$in": sorted(allowed)}},
            include=["distances"],
        )
        return {i: 1 - d for i, d in zip(result["ids"][0], result["distances"][0], strict=True)}

    def _keyword(self, query: str, n: int, allowed: set[str]) -> dict[str, float]:
        words = set(tokenize(query))
        scores = self._bm25.get_scores(tokenize(query))
        candidates = (i for i, id_ in enumerate(self._ids) if self._chunks[id_].source in allowed)
        order = sorted(candidates, key=lambda i: -scores[i])[:n]
        # BM25 can score a real match at or below zero in tiny corpora, so test for overlap.
        return {
            self._ids[i]: float(scores[i])
            for i in order
            if words & set(tokenize(self._chunks[self._ids[i]].text))
        }
