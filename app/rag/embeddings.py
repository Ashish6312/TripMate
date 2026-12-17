"""Sentence-Transformers embedding wrapper. Model is loaded once and reused."""

from functools import lru_cache

import numpy as np

from app.config.settings import settings


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer  # heavy import, done lazily

    return SentenceTransformer(settings.embedding_model)


def embed(texts: list[str]) -> np.ndarray:
    """Return L2-normalised float32 vectors, shape (len(texts), dim).

    Normalised vectors mean inner product == cosine similarity.
    """
    vecs = _model().encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    return vecs.astype("float32")
