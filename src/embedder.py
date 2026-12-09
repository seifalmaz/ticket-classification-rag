"""
embedder.py
-----------
Converts ticket text into numeric vector embeddings.

Three backends are supported behind a uniform interface
(`fit`, `transform`, `fit_transform`, `save`, `load`):
  1. SentenceTransformerEmbedder -> local semantic embeddings (all-MiniLM-L6-v2).
  2. TFIDFEmbedder               -> lightweight, 100% offline TF-IDF n-gram embedder.
  3. OpenAIEmbedder              -> OpenAI embedding API (text-embedding-3-small).

Heavy optional dependencies (`sentence_transformers`, `openai`) are imported lazily
so lightweight CLI/test runs using TF-IDF start instantaneously.
"""

from __future__ import annotations

import os
import pickle
from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion


@lru_cache(maxsize=2)
def _load_sentence_transformer(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


class TFIDFEmbedder:
    """Lightweight offline embedder combining word and character-boundary TF-IDF n-grams."""

    def __init__(self, max_features: int = 2500):
        self.vectorizer = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        max_features=max_features,
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        max_features=max_features,
                        ngram_range=(3, 5),
                        sublinear_tf=True,
                    ),
                ),
            ]
        )
        self._fitted = False

    def fit(self, texts: Iterable[str]) -> "TFIDFEmbedder":
        self.vectorizer.fit(texts)
        self._fitted = True
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Embedder must be fit() before transform().")
        return self.vectorizer.transform(texts).toarray().astype("float32")

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        self.fit(texts)
        return self.transform(texts)

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self.vectorizer, f)

    def load(self, path: str) -> "TFIDFEmbedder":
        with open(path, "rb") as f:
            self.vectorizer = pickle.load(f)
        self._fitted = True
        return self


class SentenceTransformerEmbedder:
    """Local semantic embedder using Sentence Transformers (384-dim vectors)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = _load_sentence_transformer(model_name)
        self._fitted = True

    def fit(self, texts: Iterable[str]) -> "SentenceTransformerEmbedder":
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self.model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return vectors.astype("float32")

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        return self.transform(texts)

    def save(self, path: str) -> None:
        # Pretrained model weights are managed by HuggingFace cache.
        pass

    def load(self, path: str) -> "SentenceTransformerEmbedder":
        return self


class OpenAIEmbedder:
    """Semantic embedder backed by OpenAI's Embeddings API."""

    def __init__(self, model: str = "text-embedding-3-small"):
        from openai import OpenAI

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY not set. Export it or add it to a .env file "
                "to use OpenAIEmbedder, or use 'sentence' / 'tfidf' instead."
            )
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self._fitted = True

    def fit(self, texts: Iterable[str]) -> "OpenAIEmbedder":
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        response = self.client.embeddings.create(model=self.model, input=list(texts))
        return np.array([d.embedding for d in response.data], dtype="float32")

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        return self.transform(texts)

    def save(self, path: str) -> None:
        pass

    def load(self, path: str) -> "OpenAIEmbedder":
        return self


def get_embedder(backend: str = "sentence"):
    """Instantiate an embedder backend by name ('sentence', 'tfidf', or 'openai')."""
    backend = backend.lower().strip()

    if backend == "sentence":
        return SentenceTransformerEmbedder()
    if backend == "tfidf":
        return TFIDFEmbedder()
    if backend == "openai":
        return OpenAIEmbedder()

    raise ValueError(
        f"Unknown embedder backend: '{backend}'. Expected one of: sentence, tfidf, openai."
    )
