"""Retrieve brand and performance context for a creative brief."""

from __future__ import annotations

import logging

from app.models.schemas import ContextChunk
from app.rag.embeddings import cosine_similarity
from app.rag.store import BrandDocument, MemoryBrandStore

logger = logging.getLogger("creative.rag")


class BrandRetriever:
    def __init__(self, store: MemoryBrandStore, embedder, top_k: int = 6) -> None:
        self.store = store
        self.embedder = embedder
        self.top_k = top_k

    async def retrieve(self, brand_id: str, query: str, top_k: int | None = None) -> list[ContextChunk]:
        documents = self.store.for_brand(brand_id)
        if not documents:
            logger.info("no brand documents for brand_id=%s", brand_id)
            return []

        query_vector = (await self.embedder.embed([query]))[0]
        scored: list[tuple[float, BrandDocument]] = []
        for document in documents:
            score = cosine_similarity(query_vector, document.embedding)
            scored.append((score, document))
        scored.sort(key=lambda item: item[0], reverse=True)

        limit = top_k or self.top_k
        selected = scored[:limit]
        chunks = [
            ContextChunk(
                doc_id=document.doc_id,
                kind=document.kind,
                title=document.title,
                score=round(score, 4),
                excerpt=document.text,
            )
            for score, document in selected
        ]
        logger.info(
            "retrieved brand context brand_id=%s docs=%s",
            brand_id,
            [chunk.doc_id for chunk in chunks],
        )
        return chunks
