"""Index a folder from the command line: python -m devdocs.ingest [folder]"""

import argparse
from pathlib import Path

from .config import Settings
from .index import DocumentIndex
from .models import OnnxEmbedder, OnnxReranker
from .ocr import Ocr


def main() -> None:
    settings = Settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=settings.docs_dir)
    folder = parser.parse_args().folder
    if not folder.is_dir():
        parser.error(f"{folder} is not a folder")
    ocr = Ocr() if settings.ocr else None
    index = DocumentIndex(settings, OnnxEmbedder(settings), OnnxReranker(settings), ocr)
    for name, status in index.sync(folder).items():
        print(f"{status:>10}  {name}")
    print(f"{index.chunk_count} chunks indexed")


if __name__ == "__main__":
    main()
