"""Generate, score, and rank creative variants from a campaign brief."""

from __future__ import annotations

import logging
import uuid

from app.agent.constraints import apply_creative_constraints, apply_score_guardrails
from app.llm.client import GeminiClient
from app.models.schemas import (
    Creative,
    CreativeScore,
    GenerateRequest,
    GenerateResponse,
    RankedCreative,
)
from app.prompts.context import brand_evidence, critique_brief, critique_variants, generation_brief
from app.prompts.modules import CreativeDspyProgram
from app.rag.retrieval import BrandRetriever

logger = logging.getLogger("creative.generation")


def retrieval_query(request: GenerateRequest) -> str:
    parts = [
        request.campaign_objective,
        request.target_audience,
        request.inventory_type,
        request.brand_voice or "",
        " ".join(request.performance_constraints.required_terms),
        " ".join(seed.headline for seed in request.seed_creatives),
    ]
    return " ".join(part for part in parts if part)


class CreativeGenerationAgent:
    def __init__(
        self,
        retriever: BrandRetriever,
        gemini: GeminiClient,
        context_char_budget: int = 6000,
        max_variants: int = 5,
    ) -> None:
        self.retriever = retriever
        self.gemini = gemini
        self.context_char_budget = context_char_budget
        self.max_variants = max_variants
        self.program = CreativeDspyProgram(gemini)

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        variant_count = min(request.variant_count, self.max_variants)
        request = request.model_copy(update={"variant_count": variant_count})
        chunks = await self.retriever.retrieve(request.brand_id, retrieval_query(request))
        evidence = brand_evidence(chunks, self.context_char_budget)
        prediction = await self.program.run_generate(
            brand_evidence=evidence,
            creative_brief=generation_brief(request),
        )
        payload = {"variants": list(prediction.variants or [])}
        creatives = self._parse_variants(payload, variant_count)
        creatives = [
            apply_creative_constraints(creative, request.performance_constraints)
            for creative in creatives
        ]

        scores: dict[str, CreativeScore] = {}
        if request.score_variants and creatives:
            scores = await self._score(request, creatives, chunks)

        ranked = self._rank(creatives, scores)
        recommended = ranked[0].creative.variant_id
        explanation = self._explain(ranked, chunks)
        logger.info(
            "generated creatives brand_id=%s recommended=%s retrieved=%s",
            request.brand_id,
            recommended,
            [chunk.doc_id for chunk in chunks],
        )
        return GenerateResponse(
            request_id=str(uuid.uuid4()),
            brand_id=request.brand_id,
            variants=ranked,
            recommended_variant_id=recommended,
            explanation=explanation,
            context_used=chunks,
            model=self.gemini.name,
            prompt_chars=self.program.generate_tracker.last_prompt_chars,
        )

    def _parse_variants(self, payload: dict, variant_count: int) -> list[Creative]:
        raw_variants = payload.get("variants")
        if not isinstance(raw_variants, list) or not raw_variants:
            raise ValueError("Model did not return creative variants")
        creatives: list[Creative] = []
        for index, item in enumerate(raw_variants[:variant_count], start=1):
            if not isinstance(item, dict):
                continue
            creatives.append(
                Creative(
                    variant_id=f"v{index}",
                    headline=str(item.get("headline", "")).strip() or "Untitled creative",
                    body=str(item.get("body", "")).strip() or "Product details forthcoming.",
                    cta=str(item.get("cta", "")).strip() or "Learn more",
                    image_prompt=str(item.get("image_prompt", "")).strip()
                    or "Product-first photograph in natural light.",
                    angle=str(item.get("angle", "")).strip() or "general",
                    rationale=str(item.get("rationale", "")).strip()
                    or "Generated from the campaign brief.",
                )
            )
        if not creatives:
            raise ValueError("Model variants were empty")
        return creatives

    async def _score(self, request, creatives: list[Creative], chunks) -> dict[str, CreativeScore]:
        prediction = await self.program.run_critique(
            brand_evidence=brand_evidence(chunks, self.context_char_budget),
            creative_brief=critique_brief(request),
            variants=critique_variants([creative.model_dump() for creative in creatives]),
        )
        payload = {"scores": list(prediction.scores or [])}
        scores: dict[str, CreativeScore] = {}
        for item in payload.get("scores", []):
            if not isinstance(item, dict) or "variant_id" not in item:
                continue
            score = CreativeScore(
                overall=float(item.get("overall", 0)),
                brand_fit=float(item.get("brand_fit", 0)),
                clarity=float(item.get("clarity", 0)),
                cta_strength=float(item.get("cta_strength", 0)),
                constraint_compliance=float(item.get("constraint_compliance", 0)),
                notes=str(item.get("notes", "")),
            )
            scores[str(item["variant_id"])] = score
        guarded: dict[str, CreativeScore] = {}
        for creative in creatives:
            score = scores.get(
                creative.variant_id,
                CreativeScore(
                    overall=50,
                    brand_fit=50,
                    clarity=50,
                    cta_strength=50,
                    constraint_compliance=50,
                    notes="Default score because the critic omitted this variant.",
                ),
            )
            guarded[creative.variant_id] = apply_score_guardrails(
                score, creative, request.performance_constraints
            )
        return guarded

    def _rank(
        self,
        creatives: list[Creative],
        scores: dict[str, CreativeScore],
    ) -> list[RankedCreative]:
        def sort_key(creative: Creative) -> tuple[float, str]:
            score = scores.get(creative.variant_id)
            overall = score.overall if score else 0.0
            return (-overall, creative.variant_id)

        ordered = sorted(creatives, key=sort_key)
        ranked: list[RankedCreative] = []
        for index, creative in enumerate(ordered, start=1):
            ranked.append(
                RankedCreative(
                    rank=index,
                    creative=creative,
                    score=scores.get(creative.variant_id),
                )
            )
        if ranked:
            winner = ranked[0]
            logger.info(
                "preferred variant=%s reason=%s",
                winner.creative.variant_id,
                winner.score.notes if winner.score else winner.creative.rationale,
            )
        return ranked

    def _explain(self, ranked: list[RankedCreative], chunks) -> str:
        if not ranked:
            return "No variants were generated."
        winner = ranked[0]
        retrieved = ", ".join(chunk.doc_id for chunk in chunks) or "no brand documents"
        score_text = (
            f"score {winner.score.overall:.0f}"
            if winner.score
            else "unscored"
        )
        return (
            f"Recommended {winner.creative.variant_id} ({winner.creative.angle}, {score_text}). "
            f"{winner.creative.rationale} Retrieved context: {retrieved}."
        )
