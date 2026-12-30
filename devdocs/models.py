"""Local ONNX models (no PyTorch needed) behind two tiny interfaces."""

import os
from typing import Protocol

from .config import Settings

# ONNX defaults to one thread per core, which measured slower than 4 when reranking.
THREADS = min(4, os.cpu_count() or 1)


class Embedder(Protocol):
    def documents(self, texts: list[str]) -> list[list[float]]: ...
    def query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    def scores(self, query: str, texts: list[str]) -> list[float]: ...


class OnnxEmbedder:
    def __init__(self, settings: Settings):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(
            settings.embed_model, cache_dir=str(settings.model_cache), threads=THREADS
        )

    def documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.passage_embed(texts)]

    def query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


class OnnxReranker:
    def __init__(self, settings: Settings):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(
            settings.rerank_model, cache_dir=str(settings.model_cache), threads=THREADS
        )

    def scores(self, query: str, texts: list[str]) -> list[float]:
        # Batches are padded to their longest text, so group similar lengths together.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        ranked = self._model.rerank(query, [texts[i] for i in order], batch_size=4)
        scores = [0.0] * len(texts)
        for i, score in zip(order, ranked, strict=True):
            scores[i] = float(score)
        return scores
