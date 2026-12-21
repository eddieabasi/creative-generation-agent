"""Gemini-oriented prompt templates and context assembly.

The prompt layer is a set of explicit modules: system role, retrieved
evidence, brief, constraints, and a JSON contract. This stays lightweight
enough to test, while remaining easy to swap for DSPy signatures later.
LiteLLM or Vertex clients receive the same assembled strings.
"""

from __future__ import annotations

from app.models.schemas import (
    ContextChunk,
    GenerateRequest,
    OptimizeRequest,
    SeedCreative,
)

GEMINI_SYSTEM = """You are a senior advertising creative director writing for Gemini.
Follow retrieved brand evidence over generic marketing language.
Return only valid JSON that matches the requested schema.
Do not invent medical claims, guaranteed outcomes, or competitor attacks.
Respect character limits exactly.
Keep image prompts photographic and specific: subject, terrain or set, light, crop.
"""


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


def assemble_context(
    *,
    brief_lines: list[str],
    chunks: list[ContextChunk],
    char_budget: int,
) -> str:
    evidence = summarize_chunks(chunks, char_budget)
    brief = "\n".join(brief_lines)
    if evidence:
        return f"Retrieved brand evidence:\n{evidence}\n\nCreative brief:\n{brief}"
    return f"Retrieved brand evidence:\n(none)\n\nCreative brief:\n{brief}"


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


def build_generation_prompt(
    request: GenerateRequest,
    chunks: list[ContextChunk],
    char_budget: int,
) -> tuple[str, str]:
    brief_lines = [
        f"brand_id: {request.brand_id}",
        f"campaign_objective: {request.campaign_objective}",
        f"target_audience: {request.target_audience}",
        f"inventory_type: {request.inventory_type}",
        f"brand_voice_override: {request.brand_voice or '(use retrieved voice)'}",
        f"variant_count: {request.variant_count}",
        *_constraint_lines(request.performance_constraints),
        *_seed_lines(request.seed_creatives),
    ]
    user = assemble_context(
        brief_lines=brief_lines,
        chunks=chunks,
        char_budget=char_budget,
    )
    user += """

Task: generate distinct creative variants.
JSON schema:
{
  "variants": [
    {
      "headline": "string",
      "body": "string",
      "cta": "string",
      "image_prompt": "string",
      "angle": "string",
      "rationale": "string"
    }
  ]
}
Use different angles such as product proof, use-case, and time-of-day.
Ground each rationale in retrieved evidence or the brief.
"""
    return GEMINI_SYSTEM, user


def build_critique_prompt(
    request: GenerateRequest | OptimizeRequest,
    variants: list[dict],
    chunks: list[ContextChunk],
    char_budget: int,
) -> tuple[str, str]:
    brief_lines = [
        f"brand_id: {request.brand_id}",
        f"campaign_objective: {request.campaign_objective}",
        f"target_audience: {request.target_audience}",
        f"inventory_type: {request.inventory_type}",
        *_constraint_lines(request.performance_constraints),
        "variants:",
    ]
    for variant in variants:
        brief_lines.append(
            f"- {variant.get('variant_id', 'v1')}: {variant.get('headline', '')} | "
            f"{variant.get('body', '')} | {variant.get('cta', '')}"
        )
    user = assemble_context(
        brief_lines=brief_lines,
        chunks=chunks,
        char_budget=char_budget,
    )
    user += """

Task: score each variant from 0 to 100.
JSON schema:
{
  "scores": [
    {
      "variant_id": "string",
      "overall": 0,
      "brand_fit": 0,
      "clarity": 0,
      "cta_strength": 0,
      "constraint_compliance": 0,
      "notes": "string"
    }
  ]
}
Penalize hype, forbidden claims, and missing product specifics.
"""
    return GEMINI_SYSTEM, user


def build_optimize_prompt(
    request: OptimizeRequest,
    chunks: list[ContextChunk],
    char_budget: int,
) -> tuple[str, str]:
    brief_lines = [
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
    user = assemble_context(
        brief_lines=brief_lines,
        chunks=chunks,
        char_budget=char_budget,
    )
    user += """

Task: refine the current creative using the feedback and brand evidence.
JSON schema:
{
  "headline": "string",
  "body": "string",
  "cta": "string",
  "image_prompt": "string",
  "angle": "string",
  "rationale": "string",
  "changes": ["string"]
}
Keep what already works. Change only what the feedback and constraints require.
"""
    return GEMINI_SYSTEM, user
