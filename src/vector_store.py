"""
vector_store.py
---------------
Vector similarity index for storing ticket embeddings and retrieving the
most similar historical tickets using cosine similarity (inner product over
L2-normalized vectors).

Uses FAISS (`IndexFlatIP`) when available, with a transparent NumPy cosine
similarity fallback so retrieval and tests run reliably in any environment.
"""

from __future__ import annotations

import logging
import os
import pickle
from typing import Any, List, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    import faiss  # type: ignore

    FAISS_AVAILABLE = True
except ImportError:
    faiss = None
    FAISS_AVAILABLE = False


class TicketVectorStore:
    """Cosine-similarity vector store backed by FAISS (with NumPy fallback)."""

    def __init__(self, dim: int):
        if dim <= 0:
            raise ValueError(f"Vector dimension must be positive, got {dim}.")
        self.dim = int(dim)
        self.metadata: List[dict[str, Any]] = []
        self._use_faiss = FAISS_AVAILABLE

        if self._use_faiss:
            self.index = faiss.IndexFlatIP(self.dim)
            self._vectors = None
        else:
            self.index = None
            self._vectors = np.empty((0, self.dim), dtype="float32")

    def __len__(self) -> int:
        return len(self.metadata)

    @property
    def backend_name(self) -> str:
        return "FAISS (IndexFlatIP)" if self._use_faiss else "NumPy (Cosine Fallback)"

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        arr = np.asarray(vectors, dtype="float32")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-10, norms)
        return arr / norms

    def add(self, vectors: np.ndarray, metadata: List[dict[str, Any]]) -> None:
        """Add embeddings and their parallel metadata records to the index."""
        normalized = self._normalize(vectors)
        if normalized.shape[1] != self.dim:
            raise ValueError(
                f"Expected vectors of dimension {self.dim}, got {normalized.shape[1]}."
            )
        if len(normalized) != len(metadata):
            raise ValueError(
                f"Mismatch between vectors ({len(normalized)}) and metadata ({len(metadata)})."
            )

        if self._use_faiss:
            self.index.add(normalized)
        else:
            self._vectors = np.vstack([self._vectors, normalized])

        self.metadata.extend(metadata)

    def search(
        self, query_vector: np.ndarray, top_k: int = 5
    ) -> List[Tuple[dict[str, Any], float]]:
        """Return up to `top_k` most similar items as `(metadata, similarity)` tuples."""
        if len(self.metadata) == 0:
            return []

        k = min(max(int(top_k), 1), len(self.metadata))
        normalized_query = self._normalize(query_vector)

        if self._use_faiss:
            scores, indices = self.index.search(normalized_query, k)
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx == -1:
                    continue
                results.append((self.metadata[idx], float(score)))
            return results

        # NumPy exact inner-product fallback
        scores = (self._vectors @ normalized_query[0]).astype("float32")
        top_indices = np.argsort(scores)[::-1][:k]
        return [(self.metadata[int(idx)], float(scores[int(idx)])) for idx in top_indices]

    def save(self, index_path: str, metadata_path: str) -> None:
        """Persist index and metadata to disk."""
        if self._use_faiss:
            faiss.write_index(self.index, index_path)
            payload = {"dim": self.dim, "metadata": self.metadata, "backend": "faiss"}
        else:
            vectors_path = f"{index_path}.npy"
            np.save(vectors_path, self._vectors)
            payload = {
                "dim": self.dim,
                "metadata": self.metadata,
                "backend": "numpy",
                "vectors_path": os.path.basename(vectors_path),
            }

        with open(metadata_path, "wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, index_path: str, metadata_path: str) -> "TicketVectorStore":
        """Load a persisted vector store from disk."""
        with open(metadata_path, "rb") as f:
            data = pickle.load(f)

        store = cls(dim=data["dim"])
        store.metadata = data["metadata"]
        saved_backend = data.get("backend", "faiss")

        if saved_backend == "faiss":
            if not FAISS_AVAILABLE:
                raise RuntimeError(
                    "This index was built with FAISS, but 'faiss-cpu' is not installed. "
                    "Install faiss-cpu or rebuild the index."
                )
            store._use_faiss = True
            store.index = faiss.read_index(index_path)
            store._vectors = None
        else:
            vectors_file = os.path.join(
                os.path.dirname(index_path),
                data.get("vectors_path", f"{os.path.basename(index_path)}.npy"),
            )
            vectors = np.load(vectors_file).astype("float32")
            if FAISS_AVAILABLE:
                store._use_faiss = True
                store.index = faiss.IndexFlatIP(store.dim)
                if len(vectors) > 0:
                    store.index.add(vectors)
                store._vectors = None
            else:
                store._use_faiss = False
                store.index = None
                store._vectors = vectors

        return store
