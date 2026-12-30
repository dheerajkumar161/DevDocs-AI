"""PDF rendering. PDFium is not thread-safe, so every call goes through one lock."""

import threading
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image

_lock = threading.Lock()


def render_page(path: Path, page: int, width: int = 1400) -> Image.Image:
    with _lock, pdfium.PdfDocument(path) as pdf:
        if not 1 <= page <= len(pdf):
            raise IndexError(page)
        sheet = pdf[page - 1]
        # Bounded in both directions, so odd page sizes can't exhaust memory.
        scale = width / max(sheet.get_size())
        return sheet.render(scale=scale).to_pil().copy()


def largest_images(path: Path) -> list[float]:
    """For each page, the share of its area covered by its largest picture."""
    shares = []
    with _lock, pdfium.PdfDocument(path) as pdf:
        for sheet in pdf:
            page_width, page_height = sheet.get_size()
            largest = 0.0
            for item in sheet.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE]):
                left, bottom, right, top = item.get_bounds()
                share = (right - left) * (top - bottom) / (page_width * page_height)
                largest = max(largest, share)
            shares.append(largest)
    return shares
