import pytest

from devdocs.loaders import html_to_text, load, split_markdown


def test_markdown_splits_on_headings_but_not_code_comments():
    text = "intro\n# Install\nrun it\n```bash\n# not a heading\npip install x\n```\n## Usage\ngo"
    sections = split_markdown(text)
    assert [s.heading for s in sections] == [None, "Install", "Usage"]
    assert "# not a heading" in sections[1].text


def test_html_drops_scripts_and_keeps_block_breaks():
    html = "<h1>Title</h1><script>alert(1)</script><p>Tom &amp; Jo</p>"
    assert html_to_text(html) == "Title\nTom & Jo"


def test_rejects_unknown_types(tmp_path):
    path = tmp_path / "a.exe"
    path.write_bytes(b"x")
    with pytest.raises(ValueError, match="Unsupported"):
        load(path)
