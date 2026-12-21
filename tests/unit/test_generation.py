from pathlib import Path

import pytest

from app.agent.generation import CreativeGenerationAgent
from app.llm.client import MockGeminiClient
from app.models.schemas import GenerateRequest
from app.rag.embeddings import LocalHashEmbeddingClient
from app.rag.retrieval import BrandRetriever
from app.rag.store import load_brand_library

LIBRARY = Path(__file__).resolve().parents[2] / "data" / "brand_library.json"


@pytest.fixture
async def agent():
    embedder = LocalHashEmbeddingClient()
    store = await load_brand_library(LIBRARY, embedder)
    retriever = BrandRetriever(store, embedder, top_k=6)
    return CreativeGenerationAgent(retriever, MockGeminiClient())


async def test_generation_returns_ranked_scored_variants(agent, brief):
    result = await agent.generate(GenerateRequest.model_validate(brief))
    assert result.brand_id == "northstar-outdoor"
    assert len(result.variants) == 3
    assert result.variants[0].rank == 1
    assert result.recommended_variant_id == result.variants[0].creative.variant_id
    assert result.variants[0].score is not None
    assert result.context_used
    assert result.model == "mock-gemini"
    headlines = [item.creative.headline for item in result.variants]
    assert all(len(headline) <= 40 for headline in headlines)
    assert result.variants[0].score.overall >= 80
    assert "beast" not in result.variants[0].creative.headline.lower()
    retrieved = " ".join(chunk.excerpt.lower() for chunk in result.context_used)
    winner = result.variants[0].creative
    winner_text = f"{winner.headline} {winner.body}".lower()
    assert any(token in winner_text for token in retrieved.split() if len(token) > 4)


async def test_generation_can_skip_scoring(agent, brief):
    brief = {**brief, "score_variants": False}
    result = await agent.generate(GenerateRequest.model_validate(brief))
    assert all(item.score is None for item in result.variants)


async def test_forbidden_claim_is_penalized(agent, brief):
    class ForbiddenClient(MockGeminiClient):
        async def complete_json(self, *, system: str, user: str, purpose: str):
            payload = await super().complete_json(system=system, user=user, purpose=purpose)
            if purpose == "generate":
                payload["variants"][0]["body"] = "This shoe can cure injury after one run."
            return payload

    embedder = LocalHashEmbeddingClient()
    store = await load_brand_library(LIBRARY, embedder)
    guarded = CreativeGenerationAgent(
        BrandRetriever(store, embedder, top_k=6),
        ForbiddenClient(),
    )
    brief = {
        **brief,
        "performance_constraints": {
            **brief["performance_constraints"],
            "forbidden_claims": ["cure injury"],
        },
    }
    result = await guarded.generate(GenerateRequest.model_validate(brief))
    flagged = [
        item
        for item in result.variants
        if item.score and "forbidden claims" in item.score.notes
    ]
    assert flagged
    assert flagged[0].score.overall < 88
