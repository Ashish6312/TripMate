"""search_destination_guide tool: semantic search over the destination knowledge base."""

from functools import lru_cache

from pydantic import BaseModel, Field, ValidationError, field_validator

from app.config.logging_setup import log_event
from app.config.settings import settings
from app.rag.vector_store import VectorStore, get_store

# Below this cosine score a chunk is treated as unrelated. Chosen from measured scores with
# all-mpnet-base-v2: correct hits >= 0.51, off-topic queries (Paris, pizza) <= 0.27.
MIN_SCORE = 0.40


class GuideQuery(BaseModel):
    query: str = Field(min_length=3, max_length=300)

    @field_validator("query")
    @classmethod
    def strip(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 3:
            raise ValueError("query too short")
        return v


@lru_cache(maxsize=1)
def _store() -> VectorStore:
    return get_store()


def covered_destinations() -> list[str]:
    return sorted({f"{c.city}, {c.country}" for c in _store().chunks})


def search_destination_guide(query: str, k: int | None = None, store: VectorStore | None = None) -> list[str]:
    """Return the most relevant guide chunks for a question.

    Never raises. If nothing relevant is found, or something fails, a single
    string starting with NO_RESULTS: or ERROR: is returned so the LLM can say so
    honestly instead of guessing.
    """
    try:
        q = GuideQuery(query=query).query
        store = store or _store()
        hits = store.search(q, k or settings.rag_top_k)
        relevant = [(c, s) for c, s in hits if s >= MIN_SCORE]
        log_event(
            "rag_search",
            query=q,
            hits=[{"chunk": f"{c.city}/{c.section}", "score": round(s, 3)} for c, s in hits],
            kept=len(relevant),
        )
        if not relevant:
            cities = sorted({f"{c.city}, {c.country}" for c in store.chunks})
            covered = "; ".join(cities)
            return [f"NO_RESULTS: The destination guide has nothing relevant. It only covers: {covered}."]
        return [c.render() for c, _ in relevant]
    except ValidationError:
        log_event("rag_error", query=query, error_type="invalid_input")
        return ["ERROR: invalid search query (must be 3-300 characters)."]
    except Exception as e:
        log_event("rag_error", query=query, error_type="internal_error", error=type(e).__name__)
        return [f"ERROR: destination guide search failed ({type(e).__name__})."]
