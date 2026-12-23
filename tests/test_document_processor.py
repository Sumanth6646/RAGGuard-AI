
import pytest
import pymupdf

from src.document_processor import (
    clean_text,
    extract_text_from_pdf,
    extract_text_from_txt,
    extract_document_text
)


def create_sample_pdf():
    """Create an in-memory PDF for testing."""
    document = pymupdf.open()

    page = document.new_page()
    page.insert_text(
        (72, 72),
        "Cloud computing provides scalable resources."
    )

    pdf_bytes = document.tobytes()
    document.close()

    return pdf_bytes


def test_clean_text():
    text = "  Hello    World \n\n\n Python  "

    result = clean_text(text)

    assert result == "Hello World \n\n Python"


def test_extract_text_from_txt():
    content = b"Artificial Intelligence is growing rapidly."

    result = extract_text_from_txt(content)

    assert "Artificial Intelligence" in result


def test_extract_text_from_pdf():
    pdf_bytes = create_sample_pdf()

    result = extract_text_from_pdf(pdf_bytes)

    assert "Cloud computing" in result


def test_extract_document_text():
    content = b"RAGGuard AI verifies AI-generated answers."

    result = extract_document_text(
        "sample.txt",
        content
    )

    assert "RAGGuard AI" in result


def test_empty_txt():
    with pytest.raises(ValueError):
        extract_text_from_txt(b"")


def test_unsupported_file():
    with pytest.raises(ValueError):
        extract_document_text("sample.docx", b"test")
