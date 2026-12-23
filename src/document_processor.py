
import re
from pathlib import Path

import pymupdf


def clean_text(text: str) -> str:
    """
    Clean extracted document text while preserving paragraphs.
    """
    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove unnecessary spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract text from a PDF document.
    """
    if not file_bytes:
        raise ValueError("The PDF file is empty.")

    try:
        with pymupdf.open(
            stream=file_bytes,
            filetype="pdf"
        ) as document:

            extracted_pages = []

            for page in document:
                page_text = page.get_text()
                if page_text.strip():
                    extracted_pages.append(page_text)

            extracted_text = "\n\n".join(extracted_pages)

    except Exception as error:
        raise ValueError(
            f"Unable to read PDF document: {error}"
        ) from error

    cleaned_text = clean_text(extracted_text)

    if not cleaned_text:
        raise ValueError(
            "No readable text found in this PDF. "
            "It may be a scanned document."
        )

    return cleaned_text


def extract_text_from_txt(file_bytes: bytes) -> str:
    """
    Extract text from a TXT document.
    """
    if not file_bytes:
        raise ValueError("The TXT file is empty.")

    try:
        text = file_bytes.decode("utf-8-sig")

    except UnicodeDecodeError as error:
        raise ValueError(
            "Unable to decode TXT file. Please use UTF-8 encoding."
        ) from error

    cleaned_text = clean_text(text)

    if not cleaned_text:
        raise ValueError("The TXT document contains no readable text.")

    return cleaned_text


def extract_document_text(
    file_name: str,
    file_bytes: bytes
) -> str:
    """
    Automatically extract text based on file extension.
    """
    extension = Path(file_name).suffix.lower()

    if extension == ".pdf":
        return extract_text_from_pdf(file_bytes)

    elif extension == ".txt":
        return extract_text_from_txt(file_bytes)

    else:
        raise ValueError(
            f"Unsupported file format: {extension}. "
            "Only PDF and TXT files are supported."
        )
