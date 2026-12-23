
import numpy as np
import pytest

from src.embeddings import generate_embeddings


class FakeEmbeddingModel:
    """
    Lightweight fake model for testing without downloading
    actual machine-learning weights.
    """

    def encode(
        self,
        texts,
        batch_size,
        show_progress_bar,
        convert_to_numpy,
        normalize_embeddings
    ):
        vectors = []

        for text in texts:
            vector = np.array(
                [len(text), 1.0, 2.0],
                dtype=np.float32
            )

            vector = vector / np.linalg.norm(vector)
            vectors.append(vector)

        return np.array(vectors, dtype=np.float32)


def test_generate_embeddings():
    model = FakeEmbeddingModel()

    result = generate_embeddings(
        ["Cloud computing", "Artificial intelligence"],
        model=model
    )

    assert result.shape == (2, 3)


def test_embeddings_are_normalized():
    model = FakeEmbeddingModel()

    result = generate_embeddings(
        ["Cloud computing"],
        model=model
    )

    norms = np.linalg.norm(result, axis=1)

    assert np.allclose(norms, 1.0)


def test_empty_text_list():
    result = generate_embeddings([])

    assert result.shape == (0, 0)


def test_invalid_input_type():
    with pytest.raises(TypeError):
        generate_embeddings("Cloud computing")


def test_empty_string():
    with pytest.raises(ValueError):
        generate_embeddings([""])


def test_invalid_batch_size():
    with pytest.raises(ValueError):
        generate_embeddings(["Hello"], batch_size=0)


def test_invalid_text_item():
    with pytest.raises(TypeError):
        generate_embeddings(["Hello", 123])


def test_embedding_count_matches_text_count():
    model = FakeEmbeddingModel()

    texts = [
        "Cloud computing",
        "Machine learning",
        "Natural language processing"
    ]

    result = generate_embeddings(texts, model=model)

    assert result.shape[0] == len(texts)
