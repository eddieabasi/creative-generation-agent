from app.models.schemas import ContextChunk, GenerateRequest
from app.prompts.context import brand_evidence, generation_brief, summarize_chunks
from app.prompts.modules import CritiqueCreatives, GenerateCreatives, OptimizeCreative


def _chunk(doc_id: str, score: float, text: str) -> ContextChunk:
    return ContextChunk(
        doc_id=doc_id,
        kind="brand_guideline",
        title=doc_id,
        score=score,
        excerpt=text,
    )


def test_generation_brief_includes_campaign_fields(brief):
    request = GenerateRequest.model_validate(brief)
    text = generation_brief(request)
    assert "northstar-outdoor" in text
    assert "Drive spring trail-running shoe sales" in text
    assert "paid_social" in text
    assert "variant_count: 3" in text
    assert "Beast the mountain" in text


def test_context_budget_prefers_higher_scoring_chunks():
    chunks = [
        _chunk("low", 0.1, "LOW " + ("x" * 300)),
        _chunk("high", 0.9, "HIGH evidence about wet granite traction."),
    ]
    assembled = summarize_chunks(chunks, char_budget=120)
    assert "high" in assembled
    assert "low" not in assembled


def test_brand_evidence_marks_missing_chunks():
    assert brand_evidence([], char_budget=500) == "(none)"
    text = brand_evidence(
        [_chunk("ns-voice", 0.9, "Calm and specific trail language.")],
        char_budget=500,
    )
    assert "ns-voice" in text
    assert "Calm and specific trail language." in text


def test_dspy_signatures_cover_generate_critique_and_optimize():
    assert set(GenerateCreatives.input_fields) == {"brand_evidence", "creative_brief"}
    assert set(GenerateCreatives.output_fields) == {"variants"}
    assert set(CritiqueCreatives.input_fields) == {"brand_evidence", "creative_brief", "variants"}
    assert set(CritiqueCreatives.output_fields) == {"scores"}
    assert "brand_evidence" in OptimizeCreative.input_fields
    assert {"headline", "body", "cta", "changes"} <= set(OptimizeCreative.output_fields)
