
import numpy as np
import pytest

from src.retriever import EvidenceRetriever


@pytest.fixture
def sample_data():
    chunks = [
        {
            "chunk_id": 1,
            "text": "Cloud computing reduces infrastructure costs."
        },
        {
            "chunk_id": 2,
            "text": "Machine learning identifies patterns."
        },
        {
            "chunk_id": 3,
            "text": "Cloud computing provides scalable resources."
        }
    ]

    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.8, 0.6, 0.0]
        ],
        dtype=np.float32
    )

    # Normalize vectors
    embeddings /= np.linalg.norm(
        embeddings,
        axis=1,
        keepdims=True
    )

    return chunks, embeddings


def test_build_index(sample_data):
    chunks, embeddings = sample_data

    retriever = EvidenceRetriever()
    retriever.build_index(chunks, embeddings)

    assert retriever.index is not None
    assert len(retriever.chunks) == 3


def test_retrieve_relevant_chunk(sample_data):
    chunks, embeddings = sample_data

    retriever = EvidenceRetriever()
    retriever.build_index(chunks, embeddings)

    query = np.array(
        [[1.0, 0.0, 0.0]],
        dtype=np.float32
    )

    results = retriever.search(query, top_k=1)

    assert len(results) == 1
    assert results[0]["chunk_id"] == 1


def test_retrieval_score(sample_data):
    chunks, embeddings = sample_data

    retriever = EvidenceRetriever()
    retriever.build_index(chunks, embeddings)

    results = retriever.search(
        embeddings[0],
        top_k=1
    )

    assert results[0]["similarity_score"] > 0.99


def test_top_k(sample_data):
    chunks, embeddings = sample_data

    retriever = EvidenceRetriever()
    retriever.build_index(chunks, embeddings)

    results = retriever.search(
        embeddings[0],
        top_k=2
    )

    assert len(results) == 2


def test_empty_chunks():
    retriever = EvidenceRetriever()

    with pytest.raises(ValueError):
        retriever.build_index(
            [],
            np.empty((0, 3), dtype=np.float32)
        )


def test_mismatched_embeddings(sample_data):
    chunks, embeddings = sample_data

    retriever = EvidenceRetriever()

    with pytest.raises(ValueError):
        retriever.build_index(
            chunks,
            embeddings[:2]
        )


def test_search_before_index_creation():
    retriever = EvidenceRetriever()

    with pytest.raises(RuntimeError):
        retriever.search(
            np.array([1.0, 0.0, 0.0], dtype=np.float32)
        )


def test_invalid_top_k(sample_data):
    chunks, embeddings = sample_data

    retriever = EvidenceRetriever()
    retriever.build_index(chunks, embeddings)

    with pytest.raises(ValueError):
        retriever.search(embeddings[0], top_k=0)


def test_clear_index(sample_data):
    chunks, embeddings = sample_data

    retriever = EvidenceRetriever()
    retriever.build_index(chunks, embeddings)

    retriever.clear()

    assert retriever.index is None
    assert retriever.chunks == []
