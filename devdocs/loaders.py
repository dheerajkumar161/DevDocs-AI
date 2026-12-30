"""Turn files into sections of text that remember where they came from."""

import io
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

from PIL import Image, UnidentifiedImageError
from pypdf import PdfReader

from .ocr import Ocr
from .pdf import largest_images, render_page

MARKDOWN = {".md", ".markdown"}
HTML = {".html", ".htm"}
PLAIN = {".txt", ".rst", ".py", ".js", ".ts", ".java", ".go", ".json", ".yaml", ".yml", ".toml"}
IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
SUPPORTED = {".pdf", ".docx", ".pptx"} | IMAGES | MARKDOWN | HTML | PLAIN

# A PDF page is read with OCR when it has almost no text, or little text beside a big picture.
SCANNED_CHARS = 30
SPARSE_CHARS = 250
BIG_PICTURE = 0.25

Progress = Callable[[int, int], None]


@dataclass(frozen=True)
class Section:
    text: str
    page: int | None = None
    heading: str | None = None
    ocr: bool = False


def load(path: Path, ocr: Ocr | None = None, progress: Progress | None = None) -> list[Section]:
    """Read a file. Without `ocr`, text inside pictures is ignored."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {suffix or path.name}")
    if suffix == ".pdf":
        sections = load_pdf(path, ocr, progress)
    elif suffix == ".docx":
        sections = load_docx(path)
    elif suffix == ".pptx":
        sections = load_pptx(path, ocr)
    elif suffix in IMAGES:
        with Image.open(path) as image:
            sections = [Section(ocr.read(image), page=1, ocr=True)] if ocr else []
    else:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        if suffix in MARKDOWN:
            sections = split_markdown(text)
        elif suffix in HTML:
            sections = [Section(html_to_text(text))]
        else:
            sections = [Section(text)]
    return [s for s in sections if s.text.strip()]


def load_pdf(path: Path, ocr: Ocr | None, progress: Progress | None) -> list[Section]:
    texts = [(page.extract_text() or "").strip() for page in PdfReader(path).pages]
    sections = [Section(text, page=i) for i, text in enumerate(texts, 1)]
    if ocr is None:
        return sections

    todo = [
        i
        for i, (text, picture) in enumerate(zip(texts, largest_images(path), strict=True))
        if len(text) < SCANNED_CHARS or (len(text) < SPARSE_CHARS and picture >= BIG_PICTURE)
    ]
    openers = [lambda i=i: render_page(path, i + 1) for i in todo]
    for done, (i, found) in enumerate(zip(todo, ocr.read_many(openers), strict=True), 1):
        if merged := merge_ocr(texts[i], found):
            sections[i] = Section(merged, page=i + 1, ocr=True)
        if progress:
            progress(done, len(todo))
    return sections


def merge_ocr(text: str, found: str) -> str | None:
    """Add only OCR lines the text layer lacks. None means OCR found nothing new."""

    def squash(value: str) -> str:
        return re.sub(r"\W+", "", value).lower()

    known = squash(text)
    new = [line for line in found.splitlines() if squash(line) and squash(line) not in known]
    return "\n".join([text, *new]).strip() if new else None


def load_docx(path: Path) -> list[Section]:
    from docx import Document
    from docx.table import Table

    sections: list[Section] = []
    heading: str | None = None
    lines: list[str] = []
    for item in Document(str(path)).iter_inner_content():
        if isinstance(item, Table):
            lines += [" | ".join(cell.text for cell in row.cells) for row in item.rows]
            continue
        if item.text.strip() and (item.style.name or "").startswith(("Heading", "Title")):
            sections.append(Section("\n".join(lines), heading=heading))
            heading, lines = item.text.strip(), []
        lines.append(item.text)
    sections.append(Section("\n".join(lines), heading=heading))
    return sections


def load_pptx(path: Path, ocr: Ocr | None) -> list[Section]:
    from pptx import Presentation

    def walk(shapes) -> Iterator:
        for shape in shapes:
            if hasattr(shape, "shapes"):
                yield from walk(shape.shapes)
            else:
                yield shape

    sections = []
    for number, slide in enumerate(Presentation(str(path)).slides, 1):
        lines: list[str] = []
        used_ocr = False
        for shape in walk(slide.shapes):
            if shape.has_text_frame:
                lines.append(shape.text_frame.text)
            elif getattr(shape, "has_table", False):
                lines += [" | ".join(c.text for c in row.cells) for row in shape.table.rows]
            elif ocr and hasattr(shape, "image"):
                try:
                    with Image.open(io.BytesIO(shape.image.blob)) as image:
                        found = ocr.read(image)
                except (UnidentifiedImageError, OSError):  # e.g. vector artwork
                    continue
                if found:
                    lines.append(found)
                    used_ocr = True
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            lines.append(slide.notes_slide.notes_text_frame.text)
        sections.append(Section("\n".join(lines), page=number, ocr=used_ocr))
    return sections


def split_markdown(text: str) -> list[Section]:
    """Split on headings, ignoring '#' lines inside fenced code blocks."""
    sections: list[Section] = []
    heading: str | None = None
    lines: list[str] = []
    fence: str | None = None

    for line in text.splitlines():
        marker = re.match(r"\s*(```|~~~)", line)
        if marker:
            if fence is None:
                fence = marker[1]
            elif fence == marker[1]:
                fence = None
        match = None if fence else re.match(r"#{1,6}\s+(.+?)\s*#*$", line)
        if match:
            sections.append(Section("\n".join(lines), heading=heading))
            heading, lines = match[1], []
        lines.append(line)
    sections.append(Section("\n".join(lines), heading=heading))
    return [s for s in sections if s.text.strip()]


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "template"}
    BLOCK = {"p", "div", "li", "br", "tr", "pre", "section", "h1", "h2", "h3", "h4", "h5", "h6"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.skipping = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skipping += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skipping:
            self.skipping -= 1

    def handle_data(self, data):
        if not self.skipping:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    return re.sub(r"\n\s*\n+", "\n\n", "".join(parser.parts)).strip()
