"""Budget retrieved brand evidence and format DSPy module inputs."""

from __future__ import annotations

import json

from app.models.schemas import (
    ContextChunk,
    GenerateRequest,
    OptimizeRequest,
    SeedCreative,
)


def summarize_chunks(chunks: list[ContextChunk], char_budget: int) -> str:
    """Fit retrieved chunks into the context budget, dropping lowest scores first."""
    if char_budget <= 0:
        return ""
    ordered = sorted(chunks, key=lambda chunk: chunk.score, reverse=True)
    parts: list[str] = []
    used = 0
    for chunk in ordered:
        block = (
            f"[{chunk.doc_id} | {chunk.kind} | score={chunk.score:.3f}] "
            f"{chunk.title}: {chunk.excerpt}"
        )
        if used and used + len(block) + 1 > char_budget:
            remaining = char_budget - used - 1
            if remaining > 80:
                parts.append(block[: remaining - 3] + "...")
            break
        if len(block) > char_budget and not parts:
            parts.append(block[: char_budget - 3] + "...")
            break
        parts.append(block)
        used += len(block) + 1
    return "\n".join(parts)


def brand_evidence(chunks: list[ContextChunk], char_budget: int) -> str:
    evidence = summarize_chunks(chunks, char_budget)
    return evidence or "(none)"


def _constraint_lines(request_constraints) -> list[str]:
    lines = [
        f"max_headline_chars: {request_constraints.max_headline_chars}",
        f"max_body_chars: {request_constraints.max_body_chars}",
        f"forbidden_claims: {', '.join(request_constraints.forbidden_claims) or '(none)'}",
        f"required_terms: {', '.join(request_constraints.required_terms) or '(none)'}",
    ]
    if request_constraints.objective_metric:
        lines.append(f"objective_metric: {request_constraints.objective_metric}")
    return lines


def _seed_lines(seeds: list[SeedCreative]) -> list[str]:
    if not seeds:
        return ["seed_creatives: (none)"]
    lines = ["seed_creatives:"]
    for index, seed in enumerate(seeds, start=1):
        lines.append(
            f"- seed_{index}: headline={seed.headline} | body={seed.body} | "
            f"cta={seed.cta} | image_prompt={seed.image_prompt or '(none)'}"
        )
    return lines


def generation_brief(request: GenerateRequest) -> str:
    return "\n".join(
        [
            f"brand_id: {request.brand_id}",
            f"campaign_objective: {request.campaign_objective}",
            f"target_audience: {request.target_audience}",
            f"inventory_type: {request.inventory_type}",
            f"brand_voice_override: {request.brand_voice or '(use retrieved voice)'}",
            f"variant_count: {request.variant_count}",
            *_constraint_lines(request.performance_constraints),
            *_seed_lines(request.seed_creatives),
        ]
    )


def critique_brief(request: GenerateRequest | OptimizeRequest) -> str:
    return "\n".join(
        [
            f"brand_id: {request.brand_id}",
            f"campaign_objective: {request.campaign_objective}",
            f"target_audience: {request.target_audience}",
            f"inventory_type: {request.inventory_type}",
            *_constraint_lines(request.performance_constraints),
        ]
    )


def critique_variants(variants: list[dict]) -> str:
    return json.dumps(variants, ensure_ascii=True)


def optimize_brief(request: OptimizeRequest) -> str:
    return "\n".join(
        [
            f"brand_id: {request.brand_id}",
            f"campaign_objective: {request.campaign_objective}",
            f"target_audience: {request.target_audience}",
            f"inventory_type: {request.inventory_type}",
            f"brand_voice_override: {request.brand_voice or '(use retrieved voice)'}",
            f"feedback: {request.feedback}",
            f"current_headline: {request.creative.headline}",
            f"current_body: {request.creative.body}",
            f"current_cta: {request.creative.cta}",
            f"current_image_prompt: {request.creative.image_prompt or '(none)'}",
            *_constraint_lines(request.performance_constraints),
        ]
    )
