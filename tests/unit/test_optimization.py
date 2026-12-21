from pathlib import Path

import pytest

from app.agent.optimization import CreativeOptimizationAgent
from app.llm.client import MockGeminiClient
from app.models.schemas import OptimizeRequest
from app.rag.embeddings import LocalHashEmbeddingClient
from app.rag.retrieval import BrandRetriever
from app.rag.store import load_brand_library

LIBRARY = Path(__file__).resolve().parents[2] / "data" / "brand_library.json"


@pytest.fixture
async def optimizer():
    embedder = LocalHashEmbeddingClient()
    store = await load_brand_library(LIBRARY, embedder)
    return CreativeOptimizationAgent(
        BrandRetriever(store, embedder, top_k=6),
        MockGeminiClient(),
    )


async def test_optimize_refines_seed_creative(optimizer, optimize_payload):
    result = await optimizer.optimize(OptimizeRequest.model_validate(optimize_payload))
    assert result.refined.variant_id == "opt-1"
    assert result.refined.headline
    assert result.refined.cta
    assert result.changes
    assert result.score is not None
    assert result.context_used
    assert "Beast the mountain" not in result.refined.headline
    assert result.score.overall >= 80
    assert "See trail fit" == result.refined.cta
