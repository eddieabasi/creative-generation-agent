"""Deterministic creative guardrails applied after model output."""

from __future__ import annotations

from app.models.schemas import Creative, CreativeScore, PerformanceConstraints, SeedCreative


def clip(text: str, limit: int) -> str:
    value = " ".join(text.split())
    if len(value) <= limit:
        return value
    clipped = value[: max(0, limit - 1)].rstrip()
    return clipped + "…" if clipped else value[:limit]


def contains_forbidden(text: str, forbidden_claims: list[str]) -> list[str]:
    haystack = text.lower()
    return [claim for claim in forbidden_claims if claim.lower() in haystack]


def apply_creative_constraints(
    creative: Creative,
    constraints: PerformanceConstraints,
) -> Creative:
    headline = clip(creative.headline, constraints.max_headline_chars)
    body = clip(creative.body, constraints.max_body_chars)
    cta = clip(creative.cta, 40)
    return creative.model_copy(update={"headline": headline, "body": body, "cta": cta})


def compliance_penalty(creative: Creative | SeedCreative, constraints: PerformanceConstraints) -> tuple[float, list[str]]:
    notes: list[str] = []
    blob = f"{creative.headline} {creative.body} {creative.cta}"
    hits = contains_forbidden(blob, constraints.forbidden_claims)
    if hits:
        notes.append("forbidden claims: " + ", ".join(hits))
    missing = [
        term
        for term in constraints.required_terms
        if term.lower() not in blob.lower()
    ]
    if missing:
        notes.append("missing required terms: " + ", ".join(missing))
    if len(creative.headline) > constraints.max_headline_chars:
        notes.append("headline over limit")
    if len(creative.body) > constraints.max_body_chars:
        notes.append("body over limit")
    penalty = 25.0 * len(hits) + 8.0 * len(missing)
    return penalty, notes


def apply_score_guardrails(
    score: CreativeScore,
    creative: Creative,
    constraints: PerformanceConstraints,
) -> CreativeScore:
    penalty, notes = compliance_penalty(creative, constraints)
    if not notes:
        return score
    overall = max(0.0, score.overall - penalty)
    compliance = max(0.0, score.constraint_compliance - penalty)
    extra = "; ".join(notes)
    return score.model_copy(
        update={
            "overall": overall,
            "constraint_compliance": compliance,
            "notes": f"{score.notes} Guardrail: {extra}.",
        }
    )
