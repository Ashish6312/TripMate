"""Sentence-Transformers embeddings."""

from functools import lru_cache

import numpy as np

from app.config.settings import settings


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.embedding_model)


def embed(texts: list[str]) -> np.ndarray:
    """Return L2-normalised float32 vectors of shape (len(texts), dim)."""
    vecs = _model().encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    return vecs.astype("float32")
