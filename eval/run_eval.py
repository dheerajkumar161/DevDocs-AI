"""Compare retrieval strategies on labelled questions: python -m eval.run_eval

Builds throwaway indexes of documentation/, so your own uploads never affect the numbers.
OCR results already cached by the app are reused; otherwise the first run takes several minutes.
"""

import json
import re
import shutil
import statistics
import tempfile
import time
from pathlib import Path

from devdocs.config import Settings
from devdocs.index import DocumentIndex
from devdocs.models import OnnxEmbedder, OnnxReranker
from devdocs.ocr import Ocr

HERE = Path(__file__).parent
MODES = ("bm25", "dense", "hybrid", "rerank")


def squash(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def main() -> None:
    data = json.loads((HERE / "dataset.json").read_text(encoding="utf-8"))

    def pages(case: dict) -> set[tuple[str, int]]:
        return {(data["sources"][s], p) for s, numbers in case["pages"].items() for p in numbers}

    good: list[float] = []  # best score per answerable question, with the default setup

    def strategy(index: DocumentIndex, mode: str) -> dict:
        ranks, times = [], []
        for case in data["answerable"]:
            started = time.perf_counter()
            found = index.search(case["q"], k=5, mode=mode)
            times.append((time.perf_counter() - started) * 1000)
            if index.ocr and mode == "rerank":
                good.append(found[0].score)
            hits = (i for i, c in enumerate(found, 1) if (c.source, c.page) in pages(case))
            ranks.append(next(hits, None))
        n = len(ranks)
        return {
            "hit@1": round(sum(r == 1 for r in ranks) / n, 3),
            "hit@3": round(sum(r is not None and r <= 3 for r in ranks) / n, 3),
            "hit@5": round(sum(r is not None for r in ranks) / n, 3),
            "mrr@5": round(sum(1 / r for r in ranks if r) / n, 3),
            "median_ms": round(statistics.median(times), 1),
        }

    def picture_answers(index: DocumentIndex) -> str:
        """Questions whose answer text, not just the right page, reaches the prompt."""
        hits = 0
        for case in data["in_pictures"]:
            found = index.search(case["q"])
            ok = any(
                (c.source, c.page) in pages(case) and squash(case["evidence"]) in squash(c.text)
                and c.score >= settings.min_relevance
                for c in found
            )
            hits += ok
            if index.ocr:
                good.append(found[0].score)
            if index.ocr and not ok:
                print("  picture answer missed:", case["q"], [(c.page, c.score) for c in found])
        return f"{hits}/{len(data['in_pictures'])}"

    report: dict = {"questions": len(data["answerable"])}
    cache = Settings().data_dir / "ocr"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        settings = Settings(data_dir=Path(folder) / "ocr-on")
        if cache.is_dir():
            shutil.copytree(cache, settings.data_dir / "ocr")
        embedder, reranker = OnnxEmbedder(settings), OnnxReranker(settings)
        index = DocumentIndex(settings, embedder, reranker, Ocr())
        print("Indexed:", index.sync(settings.docs_dir), f"({index.chunk_count} chunks)")
        plain_settings = Settings(data_dir=Path(folder) / "ocr-off")
        plain = DocumentIndex(plain_settings, embedder, reranker)
        plain.sync(settings.docs_dir)
        index.search("warm up")

        report["chunks"] = {"ocr": index.chunk_count, "no_ocr": plain.chunk_count}
        report["modes"] = {mode: strategy(index, mode) for mode in MODES}
        report["rerank_without_ocr"] = strategy(plain, "rerank")
        report["answers_inside_pictures"] = {
            "ocr": picture_answers(index),
            "no_ocr": picture_answers(plain),
        }
        bad = [index.search(q, k=1)[0].score for q in data["unanswerable"]]

    limit = settings.min_relevance
    report["relevance_gate"] = {
        "threshold": limit,
        "answerable_accepted": f"{sum(s >= limit for s in good)}/{len(good)}",
        "unanswerable_rejected": f"{sum(s < limit for s in bad)}/{len(bad)}",
        "lowest_answerable_scores": [round(s, 2) for s in sorted(good)[:5]],
        "highest_unanswerable_scores": [round(s, 2) for s in sorted(bad)[::-1][:5]],
    }
    text = json.dumps(report, indent=2)
    print(text)
    (HERE / "results.json").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
