from pathlib import Path
import pytest

from src.data_processing import delete_raw_document, list_raw_documents, load_documents_from_dir
from src.utils import chunk_text, clean_text, sanitize_filename


def test_clean_text_normalizes_pdf_word_per_line():
    raw = "Job\n \nDescription:\n \nJunior\n \nData\n \nScientist\n \n \nKey\n \nResponsibilities"
    cleaned = clean_text(raw)
    assert "Job Description: Junior Data Scientist" in cleaned
    assert "\n\nKey Responsibilities" in cleaned


def test_chunk_text_respects_word_boundaries():
    text = " ".join(f"word{i}" for i in range(120))
    chunks = chunk_text(text, chunk_size=120, chunk_overlap=30)
    assert len(chunks) > 1
    for ch in chunks:
        assert len(ch) <= 120
        # Ensure no leading/trailing partial tokens
        for tok in ch.split():
            assert tok.startswith("word")


def test_chunk_text_validation():
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=100, chunk_overlap=-1)


def test_sanitize_filename_blocks_traversal():
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("dir\\my:doc?.pdf") == "my_doc_.pdf"
    with pytest.raises(ValueError):
        sanitize_filename("..")
    with pytest.raises(ValueError):
        sanitize_filename("")


def test_delete_raw_document_prevents_path_traversal(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("keep me", encoding="utf-8")

    with pytest.raises(ValueError):
        delete_raw_document(str(raw_dir), "../secret.txt")
    assert outside.exists()

    doc = raw_dir / "sample.txt"
    doc.write_text("hello world", encoding="utf-8")
    assert len(list_raw_documents(str(raw_dir))) == 1
    assert delete_raw_document(str(raw_dir), "sample.txt") is True
    assert not doc.exists()


def test_load_real_pdf_from_workspace():
    docs = load_documents_from_dir("data/raw_documents")
    assert len(docs) >= 1
    assert all(d["text"] and d["source"] for d in docs)
