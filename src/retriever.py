
import faiss
import numpy as np


class EvidenceRetriever:
    """
    FAISS-based evidence retrieval system.

    Stores document chunk embeddings and retrieves
    the most semantically similar passages.
    """

    def __init__(self):
        self.index = None
        self.chunks = []
        self.dimension = None

    def build_index(
        self,
        chunks: list[dict],
        embeddings: np.ndarray
    ):
        """
        Build a FAISS index from document embeddings.
        """

        if not chunks:
            raise ValueError("No document chunks provided.")

        if not isinstance(embeddings, np.ndarray):
            raise TypeError("Embeddings must be a NumPy array.")

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be two-dimensional.")

        if len(chunks) != embeddings.shape[0]:
            raise ValueError(
                "Number of chunks and embeddings must match."
            )

        if embeddings.shape[1] == 0:
            raise ValueError("Embedding dimension cannot be zero.")

        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings contain invalid values.")

        vectors = np.ascontiguousarray(
            embeddings,
            dtype=np.float32
        )

        norms = np.linalg.norm(vectors, axis=1)

        if not np.allclose(norms, 1.0, atol=1e-4):
            raise ValueError(
                "Embeddings must be normalized before indexing."
            )

        self.dimension = vectors.shape[1]

        # Inner product on normalized vectors = cosine similarity.
        self.index = faiss.IndexFlatIP(self.dimension)

        self.index.add(vectors)

        # Keep original document metadata.
        self.chunks = list(chunks)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 3
    ) -> list[dict]:
        """
        Retrieve the top matching document chunks.

        Returns:
            List of chunks with similarity scores.
        """

        if self.index is None:
            raise RuntimeError(
                "FAISS index has not been built."
            )

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if not isinstance(query_embedding, np.ndarray):
            raise TypeError(
                "Query embedding must be a NumPy array."
            )

        query = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        if query.ndim == 1:
            query = query.reshape(1, -1)

        if query.ndim != 2 or query.shape[0] != 1:
            raise ValueError(
                "Provide exactly one query embedding."
            )

        if query.shape[1] != self.dimension:
            raise ValueError(
                "Query embedding dimension does not match index."
            )

        if not np.isfinite(query).all():
            raise ValueError("Query contains invalid values.")

        query_norm = np.linalg.norm(query, axis=1)

        if not np.allclose(query_norm, 1.0, atol=1e-4):
            raise ValueError(
                "Query embedding must be normalized."
            )

        search_count = min(top_k, len(self.chunks))

        scores, indices = self.index.search(
            np.ascontiguousarray(query),
            search_count
        )

        results = []

        for score, index_position in zip(
            scores[0],
            indices[0]
        ):
            if index_position == -1:
                continue

            chunk = self.chunks[int(index_position)]

            results.append({
                **chunk,
                "similarity_score": float(score)
            })

        return results

    def clear(self):
        """
        Clear the current vector index and document chunks.
        """

        self.index = None
        self.chunks = []
        self.dimension = None
