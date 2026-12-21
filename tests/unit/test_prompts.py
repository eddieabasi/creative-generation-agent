from app.models.schemas import ContextChunk, GenerateRequest
from app.prompts.templates import (
    assemble_context,
    build_generation_prompt,
    summarize_chunks,
)


def _chunk(doc_id: str, score: float, text: str) -> ContextChunk:
    return ContextChunk(
        doc_id=doc_id,
        kind="brand_guideline",
        title=doc_id,
        score=score,
        excerpt=text,
    )


def test_generation_prompt_includes_brief_and_json_contract(brief):
    request = GenerateRequest.model_validate(brief)
    chunks = [_chunk("ns-voice", 0.9, "Calm and specific trail language.")]
    system, user = build_generation_prompt(request, chunks, char_budget=2000)

    assert "Gemini" in system
    assert "northstar-outdoor" in user
    assert "Drive spring trail-running shoe sales" in user
    assert "paid_social" in user
    assert "variant_count: 3" in user
    assert "ns-voice" in user
    assert "image_prompt" in user
    assert "Beast the mountain" in user


def test_context_budget_prefers_higher_scoring_chunks():
    chunks = [
        _chunk("low", 0.1, "LOW " + ("x" * 300)),
        _chunk("high", 0.9, "HIGH evidence about wet granite traction."),
    ]
    assembled = summarize_chunks(chunks, char_budget=120)
    assert "high" in assembled
    assert "low" not in assembled


def test_assemble_context_handles_missing_evidence():
    text = assemble_context(brief_lines=["brand_id: demo"], chunks=[], char_budget=500)
    assert "(none)" in text
    assert "brand_id: demo" in text
