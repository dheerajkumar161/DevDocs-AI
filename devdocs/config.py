from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Every field can be overridden with a DEVDOCS_* environment variable or .env entry."""

    model_config = SettingsConfigDict(env_prefix="DEVDOCS_", env_file=".env", extra="ignore")

    docs_dir: Path = Path("documentation")
    data_dir: Path = Path("data")
    model_cache: Path = Path("model_cache")

    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    ollama_url: str = "http://localhost:11434"
    llm_model: str = ""  # empty: use the first model installed in Ollama

    chunk_size: int = 384
    chunk_overlap: int = 48
    candidates: int = 20  # fetched from each retriever before fusion and reranking
    top_k: int = 4
    # Cross-encoder logit below which nothing is considered relevant. See eval/run_eval.py.
    min_relevance: float = -8.0

    ocr: bool = True  # read scanned pages, images and pictures of code

    history_turns: int = 3
    max_upload_mb: int = 25
    read_only: bool = False  # disables upload and delete, for shared or public demos
