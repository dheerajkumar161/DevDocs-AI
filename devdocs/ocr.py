"""Local OCR for scanned pages, screenshots and pictures of code."""

import os
import threading
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageOps

MIN_CONFIDENCE = 0.6
MAX_SIDE = 2000


class Ocr:
    """Reads several images at once. Models load on first use, once per worker.

    One thread per worker measured fastest. The upside-down text check is off to save time.
    """

    def __init__(self) -> None:
        workers = max(1, min(4, (os.cpu_count() or 1) // 4))
        self._pool = ThreadPoolExecutor(workers, thread_name_prefix="ocr")
        self._local = threading.local()
        self._stopped = threading.Event()

    def read(self, image: Image.Image) -> str:
        import numpy as np

        if self._stopped.is_set():
            raise RuntimeError("OCR was stopped")
        if not hasattr(self._local, "engine"):
            from rapidocr_onnxruntime import RapidOCR

            self._local.engine = RapidOCR(intra_op_num_threads=1)
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((MAX_SIDE, MAX_SIDE))
        lines, _ = self._local.engine(np.asarray(image)[:, :, ::-1], use_cls=False)
        return "\n".join(text for _, text, score in lines or [] if float(score) >= MIN_CONFIDENCE)

    def read_many(self, images: Iterable[Callable[[], Image.Image]]) -> Iterator[str]:
        """Read lazily opened images in parallel, yielding results in order."""
        return self._pool.map(lambda open_image: self.read(open_image()), images)

    def stop(self) -> None:
        self._stopped.set()
        self._pool.shutdown(wait=False, cancel_futures=True)
