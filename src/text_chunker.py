
import re


def chunk_text(
    text: str,
    chunk_size: int = 200,
    overlap: int = 40
) -> list[dict]:
    """
    Divide text into overlapping chunks.

    Args:
        text: Extracted document text.
        chunk_size: Maximum words per chunk.
        overlap: Number of overlapping words.

    Returns:
        List of dictionaries containing chunk IDs and text.
    """

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0:
        raise ValueError("Overlap cannot be negative.")

    if overlap >= chunk_size:
        raise ValueError(
            "Overlap must be smaller than chunk size."
        )

    words = text.split()

    if not words:
        return []

    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):

        end = min(start + chunk_size, len(words))

        chunk_words = words[start:end]

        chunk = " ".join(chunk_words)

        chunks.append({
            "chunk_id": len(chunks) + 1,
            "text": chunk,
            "start_word": start,
            "end_word": end
        })

        if end == len(words):
            break

    return chunks
