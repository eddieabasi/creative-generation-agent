"""In-memory brand library store.

The MVP keeps brand guidelines, tone examples, do/don't rules, and past
creative performance in process memory, loaded from a JSON file. This avoids
paid Cloud SQL while the retrieval contract stays the same. A later Cloud SQL
or pgvector store can replace MemoryBrandStore without changing the agent.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class BrandDocument:
    doc_id: str
    brand_id: str
    kind: str
    title: str
    text: str
    embedding: list[float] = field(default_factory=list)


class MemoryBrandStore:
    def __init__(self) -> None:
        self._documents: list[BrandDocument] = []

    def add(self, document: BrandDocument) -> None:
        self._documents.append(document)

    def extend(self, documents: list[BrandDocument]) -> None:
        self._documents.extend(documents)

    def all(self) -> list[BrandDocument]:
        return list(self._documents)

    def for_brand(self, brand_id: str) -> list[BrandDocument]:
        return [doc for doc in self._documents if doc.brand_id == brand_id]

    def __len__(self) -> int:
        return len(self._documents)


def load_library_payload(path: str | Path) -> dict:
    library_path = Path(path)
    if not library_path.is_file():
        raise FileNotFoundError(f"Brand library not found: {library_path}")
    return json.loads(library_path.read_text(encoding="utf-8"))


async def load_brand_library(path: str | Path, embedder) -> MemoryBrandStore:
    payload = load_library_payload(path)
    store = MemoryBrandStore()
    pending: list[tuple[str, str, str, str, str]] = []
    for brand in payload.get("brands", []):
        brand_id = str(brand["brand_id"]).strip().lower()
        for document in brand.get("documents", []):
            pending.append(
                (
                    str(document["doc_id"]),
                    brand_id,
                    str(document["kind"]),
                    str(document["title"]),
                    str(document["text"]),
                )
            )
    vectors = await embedder.embed([item[4] for item in pending]) if pending else []
    for item, vector in zip(pending, vectors, strict=True):
        store.add(
            BrandDocument(
                doc_id=item[0],
                brand_id=item[1],
                kind=item[2],
                title=item[3],
                text=item[4],
                embedding=vector,
            )
        )
    return store
