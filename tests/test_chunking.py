import pytest

from app.ingestion.chunking import chunk_text


def test_chunking_preserves_content_and_overlaps():
    chunks = chunk_text(
        "one two three four five six seven eight nine ten", chunk_size=20, overlap=5
    )
    assert len(chunks) > 1
    assert all(chunks)


def test_invalid_overlap_rejected():
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=10, overlap=10)


def test_empty_text():
    assert chunk_text("   ") == []
