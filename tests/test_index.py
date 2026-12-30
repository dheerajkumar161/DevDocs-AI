import pytest

from devdocs.index import DocumentIndex, reciprocal_rank_fusion, searchable, tokenize


def write(folder, name, text):
    folder.mkdir(exist_ok=True)
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


def test_tokenize_splits_identifiers():
    tokens = tokenize("getUserName max_tokens HTTPServer")
    assert {"getusername", "user", "max_tokens", "max", "http", "server"} <= set(tokens)


def test_maths_glyphs_match_plain_names():
    assert searchable("𝛽1 and ς") == "beta1 and sigma"


def test_fusion_rewards_agreement():
    assert list(reciprocal_rank_fusion([["a", "b"], ["b", "c"]])) == ["b", "a", "c"]


def test_reindexing_is_idempotent_and_replaces_changed_files(index, tmp_path):
    path = write(tmp_path, "guide.md", "# Setup\nInstall the zebra package")
    assert index.add(path) == "added"
    count = index.chunk_count
    assert index.add(path) == "unchanged"
    assert index.chunk_count == count

    write(tmp_path, "guide.md", "# Setup\nInstall the giraffe package")
    assert index.add(path) == "updated"
    assert index.search("zebra", mode="bm25") == []
    assert index.search("giraffe", mode="bm25")[0].heading == "Setup"


def test_failed_update_keeps_old_version(index, tmp_path):
    path = write(tmp_path, "guide.md", "zebra")
    index.add(path)
    write(tmp_path, "guide.md", "   ")
    with pytest.raises(ValueError, match="No readable text"):
        index.add(path)
    assert index.search("zebra")


def test_duplicate_chunks_are_stored_once(index, tmp_path):
    index.add(write(tmp_path, "a.md", "# Same\ntext\n# Same\ntext"))
    assert index.chunk_count == 1


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid", "rerank"])
def test_every_mode_finds_the_right_document(index, tmp_path, mode):
    index.add(write(tmp_path, "a.md", "Configure the retry timeout"))
    index.add(write(tmp_path, "b.md", "Database migrations and rollback"))
    assert index.search("retry timeout", mode=mode)[0].source == "a.md"


def test_index_survives_restart(settings, index, tmp_path):
    index.add(write(tmp_path, "a.md", "persistent zebra"))
    reopened = DocumentIndex(settings, index.embedder, index.reranker)
    assert reopened.search("zebra")[0].source == "a.md"


def test_sync_continues_past_bad_files(index, tmp_path):
    folder = tmp_path / "docs"
    write(folder, "bad.pdf", "not a pdf")
    write(folder, "good.md", "zebra")
    results = index.sync(folder)
    assert results["good.md"] == "added"
    assert results["bad.pdf"].startswith("failed")


def test_empty_index_and_remove(index, tmp_path):
    assert index.search("anything") == []
    index.add(write(tmp_path, "a.md", "zebra"))
    assert index.remove("a.md") is True
    assert index.remove("a.md") is False
    assert index.search("zebra") == []
