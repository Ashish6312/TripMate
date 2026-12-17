"""FAISS-backed vector store with disk persistence."""

import json
from dataclasses import asdict
from pathlib import Path

import faiss

from app.config.settings import settings
from app.rag.embeddings import embed
from app.rag.ingestion import Chunk, load_chunks


class VectorStore:
    def __init__(self, index: faiss.Index, chunks: list[Chunk]):
        self.index, self.chunks = index, chunks

    @classmethod
    def from_chunks(cls, chunks: list[Chunk]) -> "VectorStore":
        vecs = embed([c.embed_text for c in chunks])
        index = faiss.IndexFlatIP(vecs.shape[1])  # exact search; inner product on unit vectors = cosine
        index.add(vecs)
        return cls(index, chunks)

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        scores, ids = self.index.search(embed([query]), min(k, len(self.chunks)))
        return [(self.chunks[i], float(s)) for i, s in zip(ids[0], scores[0], strict=True) if i != -1]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        (directory / "chunks.json").write_text(
            json.dumps([asdict(c) for c in self.chunks], indent=1), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        index = faiss.read_index(str(directory / "index.faiss"))
        chunks = [Chunk(**d) for d in json.loads((directory / "chunks.json").read_text(encoding="utf-8"))]
        return cls(index, chunks)


def build_and_save() -> VectorStore:
    store = VectorStore.from_chunks(load_chunks(settings.data_dir))
    store.save(settings.index_dir)
    return store


def get_store() -> VectorStore:
    """Load the persisted index, building it on first use if it does not exist yet."""
    if (settings.index_dir / "index.faiss").exists():
        return VectorStore.load(settings.index_dir)
    return build_and_save()
