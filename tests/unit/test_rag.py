from pathlib import Path

import pytest

from app.rag.embeddings import LocalHashEmbeddingClient, cosine_similarity
from app.rag.retrieval import BrandRetriever
from app.rag.store import load_brand_library

LIBRARY = Path(__file__).resolve().parents[2] / "data" / "brand_library.json"


@pytest.fixture
async def retriever():
    embedder = LocalHashEmbeddingClient()
    store = await load_brand_library(LIBRARY, embedder)
    return BrandRetriever(store, embedder, top_k=4), store


async def test_library_loads_seed_brands(retriever):
    _, store = retriever
    assert len(store) >= 8
    assert store.for_brand("northstar-outdoor")
    assert store.for_brand("lumen-kitchen")


async def test_retrieval_returns_northstar_context_not_other_brands(retriever):
    brand_retriever, _ = retriever
    chunks = await brand_retriever.retrieve(
        "northstar-outdoor",
        "trail running shoes wet granite paid social dawn",
    )
    assert chunks
    assert all(chunk.doc_id.startswith("ns-") for chunk in chunks)
    assert chunks[0].score >= chunks[-1].score
    joined = " ".join(chunk.excerpt.lower() for chunk in chunks)
    assert "trail" in joined or "granite" in joined or "northstar" in joined


async def test_unknown_brand_returns_no_chunks(retriever):
    brand_retriever, _ = retriever
    chunks = await brand_retriever.retrieve("missing-brand", "anything")
    assert chunks == []


def test_local_embeddings_are_deterministic_and_similar_for_overlap():
    left = LocalHashEmbeddingClient()
    # Direct function use through the client happens in async tests; check cosine here.
    from app.rag.embeddings import embed_local_text

    a = embed_local_text("wet granite trail shoe")
    b = embed_local_text("wet granite trail shoe")
    c = embed_local_text("weeknight pasta recipe")
    assert a == b
    assert cosine_similarity(a, b) == pytest.approx(1.0)
    assert cosine_similarity(a, c) < cosine_similarity(a, b)
    assert left.name == "local-hash"
