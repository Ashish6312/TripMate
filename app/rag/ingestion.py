"""Load destination guides and split them into one chunk per section.

Expected format (text before the first section heading is ignored):
    DESTINATION GUIDE: TOKYO, JAPAN
    Note: ...disclaimer...
    VISA & ENTRY
    <paragraph>
    BEST TIME TO VISIT
    ...

Rebuild the index with: python -m app.rag.ingestion
"""

from dataclasses import dataclass
from pathlib import Path

SECTIONS = ["VISA & ENTRY", "BEST TIME TO VISIT", "LOCAL CUSTOMS", "PACKING TIPS", "SAFETY & HEALTH"]
TITLE_PREFIX = "DESTINATION GUIDE:"


@dataclass(frozen=True)
class Chunk:
    city: str
    country: str
    section: str
    text: str
    source: str

    @property
    def embed_text(self) -> str:
        """Text used for embedding, prefixed with location and section to improve matching."""
        return f"{self.city}, {self.country} | {self.section.title()}: {self.text}"

    def render(self) -> str:
        """Text returned to the model."""
        return f"[{self.city}, {self.country} | {self.section.title()}] {self.text}"


def parse_guide(raw: str, source: str) -> list[Chunk]:
    lines = [ln.strip() for ln in raw.splitlines()]
    title = next((ln for ln in lines if ln.upper().startswith(TITLE_PREFIX)), None)
    if not title:
        raise ValueError(f"{source}: missing '{TITLE_PREFIX}' title line")
    place = title[len(TITLE_PREFIX) :].strip()
    city, _, country = (p.strip().title() for p in place.partition(","))

    chunks, current, body = [], None, []

    def flush():
        if current and body:
            chunks.append(Chunk(city, country, current, " ".join(body), source))

    for ln in lines:
        if ln.upper() in SECTIONS:
            flush()
            current, body = ln.upper(), []
        elif current and ln:
            body.append(ln)
    flush()

    if not chunks:
        raise ValueError(f"{source}: no known sections found")
    return chunks


def load_chunks(data_dir: Path) -> list[Chunk]:
    files = sorted(p for p in data_dir.glob("*.txt") if p.name.lower() != "readme.txt")
    if not files:
        raise FileNotFoundError(f"No destination guides found in {data_dir}")
    chunks = []
    for f in files:
        chunks.extend(parse_guide(f.read_text(encoding="utf-8"), f.name))
    return chunks


if __name__ == "__main__":
    from app.config.settings import settings
    from app.rag.vector_store import build_and_save

    store = build_and_save()
    print(f"Indexed {len(store.chunks)} chunks from {settings.data_dir} -> {settings.index_dir}")
