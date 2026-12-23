
from functools import lru_cache

import numpy as np


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=2)
def get_embedding_model(model_name: str = DEFAULT_MODEL):
    """
    Load and cache the Sentence Transformer model.
    """

    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def generate_embeddings(
    texts: list[str],
    model=None,
    batch_size: int = 32
) -> np.ndarray:
    """
    Convert a list of text strings into normalized embeddings.

    Args:
        texts: List of document chunks or sentences.
        model: Optional preloaded model, useful for testing.
        batch_size: Number of texts processed together.

    Returns:
        NumPy array containing normalized embeddings.
    """

    if not isinstance(texts, list):
        raise TypeError("Texts must be provided as a list.")

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    if any(not isinstance(text, str) for text in texts):
        raise TypeError("Every item must be a string.")

    if any(not text.strip() for text in texts):
        raise ValueError("Texts cannot contain empty strings.")

    if model is None:
        model = get_embedding_model()

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2 or embeddings.shape[0] != len(texts):
        raise ValueError("The model returned an invalid embedding shape.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid numerical values.")

    return embeddings
