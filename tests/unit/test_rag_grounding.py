from pathlib import Path

import pytest

from app.agent.generation import CreativeGenerationAgent
from app.agent.optimization import CreativeOptimizationAgent
from app.llm.client import MockGeminiClient
from app.models.schemas import ContextChunk, GenerateRequest, OptimizeRequest
from app.rag.embeddings import LocalHashEmbeddingClient
from app.rag.retrieval import BrandRetriever
from app.rag.store import load_brand_library

LIBRARY = Path(__file__).resolve().parents[2] / "data" / "brand_library.json"


class StaticRetriever:
    def __init__(self, chunks: list[ContextChunk]) -> None:
        self.chunks = chunks

    async def retrieve(self, brand_id: str, query: str, top_k: int | None = None) -> list[ContextChunk]:
        return list(self.chunks)


def _chunk(doc_id: str, text: str, score: float = 0.9) -> ContextChunk:
    return ContextChunk(
        doc_id=doc_id,
        kind="brand_guideline",
        title=doc_id,
        score=score,
        excerpt=text,
    )


def _creative_text(creative) -> str:
    return f"{creative.headline} {creative.body} {creative.cta} {creative.image_prompt}"


@pytest.fixture
async def library_agent():
    embedder = LocalHashEmbeddingClient()
    store = await load_brand_library(LIBRARY, embedder)
    retriever = BrandRetriever(store, embedder, top_k=6)
    gemini = MockGeminiClient()
    return (
        CreativeGenerationAgent(retriever, gemini),
        CreativeOptimizationAgent(retriever, gemini),
    )


async def test_generation_text_changes_when_retrieved_chunks_are_removed(library_agent, brief):
    grounded_agent, _ = library_agent
    empty_agent = CreativeGenerationAgent(StaticRetriever([]), MockGeminiClient())
    request = GenerateRequest.model_validate(brief)

    grounded = await grounded_agent.generate(request)
    empty = await empty_agent.generate(request)

    grounded_text = " ".join(_creative_text(item.creative) for item in grounded.variants)
    empty_text = " ".join(_creative_text(item.creative) for item in empty.variants)
    assert grounded.context_used
    assert empty.context_used == []
    assert grounded_text != empty_text
    assert "No retrieved brand evidence" in empty_text
    retrieved = " ".join(chunk.excerpt.lower() for chunk in grounded.context_used)
    assert any(token in grounded_text.lower() for token in retrieved.split() if len(token) > 4)


async def test_generation_text_changes_when_retrieved_chunks_change(brief):
    request = GenerateRequest.model_validate(brief)
    trail_agent = CreativeGenerationAgent(
        StaticRetriever([_chunk("trail", "obsidian harbor lantern trail grip")]),
        MockGeminiClient(),
    )
    kitchen_agent = CreativeGenerationAgent(
        StaticRetriever([_chunk("kitchen", "weeknight skillet cleanup flavor timer")]),
        MockGeminiClient(),
    )

    trail = await trail_agent.generate(request)
    kitchen = await kitchen_agent.generate(request)
    trail_text = " ".join(_creative_text(item.creative) for item in trail.variants).lower()
    kitchen_text = " ".join(_creative_text(item.creative) for item in kitchen.variants).lower()

    assert trail_text != kitchen_text
    assert "obsidian" in trail_text
    assert "weeknight" in kitchen_text
    assert "obsidian" not in kitchen_text
    assert "weeknight" not in trail_text


async def test_critique_changes_when_retrieved_context_changes(brief):
    request = GenerateRequest.model_validate({**brief, "variant_count": 1, "score_variants": True})
    shared = [_chunk("trail", "obsidian harbor lantern trail grip")]
    grounded_agent = CreativeGenerationAgent(StaticRetriever(shared), MockGeminiClient())
    empty_agent = CreativeGenerationAgent(StaticRetriever([]), MockGeminiClient())

    grounded = await grounded_agent.generate(request)
    empty = await empty_agent.generate(request)

    assert grounded.variants[0].score is not None
    assert empty.variants[0].score is not None
    assert grounded.variants[0].score.notes != empty.variants[0].score.notes
    assert grounded.variants[0].score.overall != empty.variants[0].score.overall
    assert "retrieved brand evidence" in grounded.variants[0].score.notes.lower()
    assert "no retrieved brand evidence" in empty.variants[0].score.notes.lower()


async def test_optimization_text_changes_when_retrieved_chunks_change(optimize_payload):
    request = OptimizeRequest.model_validate(optimize_payload)
    trail_agent = CreativeOptimizationAgent(
        StaticRetriever([_chunk("trail", "obsidian harbor lantern trail grip")]),
        MockGeminiClient(),
    )
    kitchen_agent = CreativeOptimizationAgent(
        StaticRetriever([_chunk("kitchen", "weeknight skillet cleanup flavor timer")]),
        MockGeminiClient(),
    )
    empty_agent = CreativeOptimizationAgent(StaticRetriever([]), MockGeminiClient())

    trail = await trail_agent.optimize(request)
    kitchen = await kitchen_agent.optimize(request)
    empty = await empty_agent.optimize(request)

    assert _creative_text(trail.refined) != _creative_text(kitchen.refined)
    assert _creative_text(trail.refined) != _creative_text(empty.refined)
    assert "obsidian" in _creative_text(trail.refined).lower()
    assert "weeknight" in _creative_text(kitchen.refined).lower()
    assert "no retrieved brand evidence" in _creative_text(empty.refined).lower()
    assert trail.score is not None and empty.score is not None
    assert trail.score.notes != empty.score.notes
