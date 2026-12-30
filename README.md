# DevDocs AI

Ask questions about your own documentation and get answers that cite the exact page or section.
Everything runs locally: search models on ONNX, the language model on [Ollama](https://ollama.com).
No API keys, and no documents leave your machine.

![A question answered with a cited PDF page](docs/screenshot.png)

## Features

- **OCR for pictures and scans**: reads scanned PDFs, screenshots and photos of code. Only pages with little text and a large picture are processed, in parallel, and results are cached.
- **Hybrid search**: embeddings (ChromaDB) and BM25 keyword search, merged with reciprocal rank fusion, then reordered by a cross-encoder.
- **Checkable answers**: inline citations open the source passage, with its PDF page or heading, and can show the original page next to the answer.
- **Refuses off-topic questions**: if nothing relevant is found, it says so without calling the language model.
- **Follow-up questions**: "what is beta1 in it?" is rewritten into a standalone search using the conversation.
- **Live document management**: upload PDF, Word, PowerPoint, images, Markdown, HTML, text or code, and choose which documents to search. Content hashes skip unchanged files and replace edited ones.
- **Streaming web UI** with saved conversations, Markdown export, answer feedback and usage stats.
- **Benchmark and tests**: labelled retrieval questions, and an offline test suite run in CI.

![Code recovered from a picture on a slide, beside the original page](docs/ocr.png)

## How it works

```mermaid
flowchart LR
  Q[Question] --> R[Rewrite follow-up]
  R --> D[Embedding search]
  R --> B[BM25 search]
  D --> F[Rank fusion]
  B --> F
  F --> C[Cross-encoder rerank]
  C --> G{Relevant?}
  G -- no --> N[Say not found]
  G -- yes --> L[LLM answer with citations]
```

## Retrieval benchmark

34 hand-labelled questions over the two sample PDFs (90 pages, 100 unique chunks), measured on a 16-thread CPU:

| Strategy | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Median latency |
|---|---|---|---|---|---|
| BM25 | 0.676 | 0.882 | 0.912 | 0.771 | 3 ms |
| Embeddings only | 0.765 | 0.824 | 0.912 | 0.812 | 14 ms |
| Hybrid | 0.706 | 0.941 | 0.941 | 0.804 | 16 ms |
| **Hybrid + rerank** (default) | **0.882** | **0.971** | **1.000** | **0.929** | 875 ms |

A second set has 16 questions whose answers appear only inside pictures. It counts a hit only when the
answer text itself reaches the prompt:

| | Without OCR | With OCR |
|---|---|---|
| Answers found | 0 / 16 | **12 / 16** |

The relevance gate accepts all 50 answerable questions and rejects 10 of 10 off-topic ones.

This is a small set, and the relevance threshold was chosen using the first question set, so treat the
numbers as a comparison between strategies rather than a general accuracy claim. They measure
retrieval, not the wording of answers. Reproduce with `python -m eval.run_eval`.

## Run it

Requires Python 3.12 and Ollama.

```bash
ollama pull qwen2.5:3b
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app
```

Open http://localhost:8000. The first start downloads the search models and indexes
`documentation/` in the background. OCR takes a few seconds per picture page, so the sample slides
need about four minutes the first time. Set `DEVDOCS_OCR=false` to skip it.
After changing files in that folder, run `python -m devdocs.ingest` with the server stopped.

With Docker, and Ollama running on the host: `docker compose up --build`. On Linux, Ollama must also
listen on an address containers can reach (`OLLAMA_HOST`).

Settings are `DEVDOCS_*` environment variables; see `.env.example` and `devdocs/config.py`.

There is no login: anyone who can reach the server can read all documents and conversations.
`DEVDOCS_READ_ONLY=true` blocks uploads and deletions but not reading, so add authentication before
exposing it publicly.

## API

Interactive docs are at `/docs`.

| Endpoint | Purpose |
|---|---|
| `POST /api/chat` | Streamed answer (Server-Sent Events) |
| `GET /query/?question=` | Plain JSON answer, for webhooks |
| `GET /api/search?q=&mode=` | Retrieval only: `bm25`, `dense`, `hybrid` or `rerank` |
| `GET`, `POST /api/documents`, `DELETE /api/documents/{name}` | Manage documents |
| `GET /api/page?document=&page=` | PDF page or image as PNG |
| `GET /api/conversations`, `GET`, `DELETE /api/conversations/{id}`, `GET .../export` | Chat history |
| `POST /api/turns/{id}/feedback`, `GET /api/stats` | Feedback and usage |
| `GET /health` | Status, without running the model |

## Development

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

Tests use fake models, so they need neither downloads nor Ollama. The first version of the project is
kept in `legacy/`.
