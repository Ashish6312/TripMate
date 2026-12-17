"""Unit tests for ingestion/chunking and the search_destination_guide tool.

Retrieval tests use the real local embedding model (no API, deterministic).
"""

import pytest

from app.config.settings import settings
from app.rag.ingestion import SECTIONS, load_chunks, parse_guide
from app.rag.vector_store import VectorStore
from app.tools.destination_rag import search_destination_guide

SAMPLE = """DESTINATION GUIDE: TESTVILLE, TESTLAND

Note: disclaimer that must not be indexed.

VISA & ENTRY
No visa needed.

PACKING TIPS
Bring an umbrella.
Also bring boots.
"""


def test_parse_guide_one_chunk_per_section():
    chunks = parse_guide(SAMPLE, "t.txt")
    assert [c.section for c in chunks] == ["VISA & ENTRY", "PACKING TIPS"]
    assert chunks[0].city == "Testville" and chunks[0].country == "Testland"
    assert chunks[1].text == "Bring an umbrella. Also bring boots."
    assert all("disclaimer" not in c.text for c in chunks)


def test_embed_text_has_location_prefix():
    c = parse_guide(SAMPLE, "t.txt")[0]
    assert c.embed_text.startswith("Testville, Testland | Visa & Entry:")


def test_parse_guide_rejects_bad_file():
    with pytest.raises(ValueError):
        parse_guide("just some text", "bad.txt")


def test_official_data_pack_gives_20_chunks():
    chunks = load_chunks(settings.data_dir)
    assert len(chunks) == 20
    assert {c.city for c in chunks} == {"Tokyo", "Reykjavik", "Bangkok", "Barcelona"}
    for city in {c.city for c in chunks}:
        assert sorted(c.section for c in chunks if c.city == city) == sorted(SECTIONS)


@pytest.fixture(scope="module")
def store():
    return VectorStore.from_chunks(load_chunks(settings.data_dir))


@pytest.mark.parametrize(
    "query,expected",
    [
        ("visa requirements for Japan", "[Tokyo, Japan | Visa & Entry]"),
        ("tipping customs in Spain", "[Barcelona, Spain | Local Customs]"),
        ("what to pack for Reykjavik in winter", "[Reykjavik, Iceland | Packing Tips]"),
        ("is Bangkok safe for tourists", "[Bangkok, Thailand | Safety & Health]"),
        ("when should I go to Iceland", "[Reykjavik, Iceland | Best Time To Visit]"),
    ],
)
def test_top_hit_is_correct_chunk(store, query, expected):
    results = search_destination_guide(query, store=store)
    assert results[0].startswith(expected)


@pytest.mark.parametrize("query", ["visa for Paris France", "best pizza recipe"])
def test_unrelated_query_returns_no_results(store, query):
    results = search_destination_guide(query, store=store)
    assert len(results) == 1 and results[0].startswith("NO_RESULTS:")
    assert "Tokyo, Japan" in results[0]  # tells the LLM what IS covered


@pytest.mark.parametrize("bad", ["", "  ", "a", "x" * 301])
def test_invalid_query(store, bad):
    assert search_destination_guide(bad, store=store)[0].startswith("ERROR: invalid")


def test_store_failure_is_reported_not_raised():
    class BrokenStore:
        chunks = []

        def search(self, q, k):
            raise RuntimeError("index corrupted")

    assert search_destination_guide("visa for Japan", store=BrokenStore())[0].startswith("ERROR:")


def test_save_and_load_roundtrip(store, tmp_path):
    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert len(loaded.chunks) == 20
    assert loaded.search("Japan visa", 1)[0][0].city == "Tokyo"
