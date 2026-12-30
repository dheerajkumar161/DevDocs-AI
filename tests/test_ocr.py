"""Everything that involves pictures: OCR, new file types and page previews."""

import io

import pytest
from docx import Document
from PIL import Image
from pptx import Presentation
from pptx.util import Inches

from devdocs.index import DocumentIndex
from devdocs.loaders import load, merge_ocr


def picture(kind="PNG", size=(200, 100)):
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, kind)
    return buffer.getvalue()


@pytest.fixture
def scan(tmp_path):
    """A PDF with two pages that are only pictures."""
    path = tmp_path / "scan.pdf"
    pages = [Image.new("RGB", (400, 300), color) for color in ("white", "grey")]
    pages[0].save(path, save_all=True, append_images=pages[1:])
    return path


def test_merge_adds_only_new_lines():
    assert merge_ocr("Gradient Descent (GD)", "gradient descent(GD)\ncode here") == (
        "Gradient Descent (GD)\ncode here"
    )
    assert merge_ocr("Title", "TITLE") is None


def test_scanned_pdf_is_read_with_progress(scan, ocr):
    seen = []
    sections = load(scan, ocr, lambda done, total: seen.append((done, total)))
    assert [(s.page, s.ocr) for s in sections] == [(1, True), (2, True)]
    assert "gradient" in sections[0].text
    assert seen == [(1, 2), (2, 2)]
    assert load(scan) == []


def test_ocr_results_are_cached(settings, index, scan, ocr):
    index.add(scan, "a.pdf")
    index.add(scan, "same-contents.pdf")
    assert ocr.calls == 2
    assert index.search("gradient")[0].ocr is True
    assert index.progress is None


def test_docx_headings_and_tables(tmp_path):
    document = Document()
    document.add_heading("Install", 1)
    document.add_paragraph("Run setup")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "port", "8000"
    path = tmp_path / "a.docx"
    document.save(path)
    [section] = load(path)
    assert section.heading == "Install"
    assert "Run setup" in section.text and "port | 8000" in section.text


def test_pptx_text_notes_and_pictures(tmp_path, ocr):
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[5])
    slide.shapes.title.text = "Optimizers"
    slide.shapes.add_picture(io.BytesIO(picture()), Inches(1), Inches(1))
    slide.notes_slide.notes_text_frame.text = "mention Adam"
    path = tmp_path / "a.pptx"
    deck.save(path)
    [section] = load(path, ocr)
    assert (section.page, section.ocr) == (1, True)
    for expected in ("Optimizers", "gradient", "mention Adam"):
        assert expected in section.text


def test_image_upload_and_preview(client):
    files = {"file": ("shot.png", picture())}
    assert client.post("/api/documents", files=files).status_code == 201
    response = client.get("/api/page", params={"document": "shot.png"})
    assert response.headers["content-type"] == "image/png"
    assert Image.open(io.BytesIO(response.content)).size == (200, 100)


def test_pdf_preview_and_cleanup(client, settings, scan):
    client.post("/api/documents", files={"file": ("scan.pdf", scan.read_bytes())})
    params = {"document": "scan.pdf", "page": 2}
    assert client.get("/api/page", params=params).status_code == 200
    assert client.get("/api/page", params={**params, "page": 3}).status_code == 404
    assert client.get("/api/page", params={"document": "../secret.pdf"}).status_code == 404
    client.delete("/api/documents/scan.pdf")
    assert client.get("/api/page", params=params).status_code == 404
    assert list((settings.data_dir / "files").iterdir()) == []


def test_shared_file_survives_deleting_one_copy(index, scan):
    index.add(scan, "a.pdf")
    index.add(scan, "b.pdf")
    index.remove("a.pdf")
    assert index.file("a.pdf") is None
    assert index.file("b.pdf").exists()


def test_without_ocr_scans_are_rejected(settings, index, scan):
    plain = DocumentIndex(settings, index.embedder, index.reranker)
    with pytest.raises(ValueError, match="No readable text"):
        plain.add(scan)


def test_search_can_be_limited_to_documents(client, tmp_path, index):
    for name in ("a.md", "b.md"):
        client.post("/api/documents", files={"file": (name, b"retry timeout " + name.encode())})
    for mode in ("dense", "bm25", "hybrid", "rerank"):
        assert {c.source for c in index.search("retry", mode=mode, sources=["b.md"])} == {"b.md"}
    assert index.search("retry", sources=[]) == []
    body = {"question": "retry timeout", "documents": ["gone.md"]}
    assert '"answered": false' in client.post("/api/chat", json=body).text


def test_export(client):
    client.post("/api/documents", files={"file": ("a.md", b"# Retries\nretry timeout")})
    client.post("/api/chat", json={"question": "retry timeout?"})
    [chat] = client.get("/api/conversations").json()
    text = client.get(f"/api/conversations/{chat['id']}/export").text
    assert "## retry timeout?" in text and "1. a.md, Retries" in text
