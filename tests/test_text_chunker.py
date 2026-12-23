
import pytest

from src.text_chunker import chunk_text


def test_empty_text():
    assert chunk_text("") == []


def test_single_chunk():
    text = " ".join(["word"] * 50)

    result = chunk_text(text, chunk_size=100, overlap=20)

    assert len(result) == 1
    assert result[0]["chunk_id"] == 1


def test_multiple_chunks():
    text = " ".join([f"word{i}" for i in range(500)])

    result = chunk_text(text, chunk_size=100, overlap=20)

    assert len(result) == 6


def test_chunk_overlap():
    text = " ".join([f"word{i}" for i in range(250)])

    result = chunk_text(text, chunk_size=100, overlap=20)

    first_chunk_words = result[0]["text"].split()
    second_chunk_words = result[1]["text"].split()

    assert first_chunk_words[-20:] == second_chunk_words[:20]


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("Hello world", chunk_size=0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("Hello world", chunk_size=100, overlap=100)


def test_chunk_metadata():
    text = " ".join([f"word{i}" for i in range(250)])

    result = chunk_text(text, chunk_size=100, overlap=20)

    assert result[0]["start_word"] == 0
    assert result[0]["end_word"] == 100
    assert result[1]["start_word"] == 80
