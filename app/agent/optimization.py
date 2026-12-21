"""Iterate an existing creative using feedback, brand context, and critique."""

from __future__ import annotations

import logging
import uuid

from app.agent.constraints import apply_creative_constraints, apply_score_guardrails
from app.llm.client import GeminiClient
from app.models.schemas import Creative, CreativeScore, OptimizeRequest, OptimizeResponse
from app.prompts.context import brand_evidence, critique_brief, critique_variants, optimize_brief
from app.prompts.modules import CreativeDspyProgram
from app.rag.retrieval import BrandRetriever

logger = logging.getLogger("creative.optimization")


class CreativeOptimizationAgent:
    def __init__(
        self,
        retriever: BrandRetriever,
        gemini: GeminiClient,
        context_char_budget: int = 6000,
    ) -> None:
        self.retriever = retriever
        self.gemini = gemini
        self.context_char_budget = context_char_budget
        self.program = CreativeDspyProgram(gemini)

    async def optimize(self, request: OptimizeRequest) -> OptimizeResponse:
        query = " ".join(
            [
                request.campaign_objective,
                request.target_audience,
                request.inventory_type,
                request.feedback,
                request.creative.headline,
                request.creative.body,
            ]
        )
        chunks = await self.retriever.retrieve(request.brand_id, query)
        prediction = await self.program.run_optimize(
            brand_evidence=brand_evidence(chunks, self.context_char_budget),
            creative_brief=optimize_brief(request),
        )
        payload = {
            "headline": prediction.headline,
            "body": prediction.body,
            "cta": prediction.cta,
            "image_prompt": prediction.image_prompt,
            "angle": prediction.angle,
            "rationale": prediction.rationale,
            "changes": list(prediction.changes or []),
        }
        refined = Creative(
            variant_id="opt-1",
            headline=str(payload.get("headline", request.creative.headline)).strip(),
            body=str(payload.get("body", request.creative.body)).strip(),
            cta=str(payload.get("cta", request.creative.cta)).strip(),
            image_prompt=str(
                payload.get("image_prompt")
                or request.creative.image_prompt
                or "Product-first photograph in natural light."
            ).strip(),
            angle=str(payload.get("angle", "refined")).strip() or "refined",
            rationale=str(payload.get("rationale", "Refined from reviewer feedback.")).strip(),
        )
        refined = apply_creative_constraints(refined, request.performance_constraints)
        changes = payload.get("changes") if isinstance(payload.get("changes"), list) else []
        change_list = [str(item) for item in changes] or self._diff(request, refined)

        score = await self._score(request, refined, chunks)
        explanation = (
            f"Refined creative using feedback and retrieved context "
            f"{', '.join(chunk.doc_id for chunk in chunks) or 'none'}. "
            f"{refined.rationale}"
        )
        logger.info(
            "optimized creative brand_id=%s changes=%s retrieved=%s",
            request.brand_id,
            change_list,
            [chunk.doc_id for chunk in chunks],
        )
        return OptimizeResponse(
            request_id=str(uuid.uuid4()),
            brand_id=request.brand_id,
            original=request.creative,
            refined=refined,
            changes=change_list,
            score=score,
            explanation=explanation,
            context_used=chunks,
            model=self.gemini.name,
        )

    async def _score(self, request: OptimizeRequest, creative: Creative, chunks) -> CreativeScore:
        prediction = await self.program.run_critique(
            brand_evidence=brand_evidence(chunks, self.context_char_budget),
            creative_brief=critique_brief(request),
            variants=critique_variants([creative.model_dump()]),
        )
        raw_scores = list(prediction.scores or [])
        item = raw_scores[0] if raw_scores and isinstance(raw_scores[0], dict) else {}
        score = CreativeScore(
            overall=float(item.get("overall", 70)),
            brand_fit=float(item.get("brand_fit", 70)),
            clarity=float(item.get("clarity", 70)),
            cta_strength=float(item.get("cta_strength", 70)),
            constraint_compliance=float(item.get("constraint_compliance", 70)),
            notes=str(item.get("notes", "Scored after refinement.")),
        )
        return apply_score_guardrails(score, creative, request.performance_constraints)

    def _diff(self, request: OptimizeRequest, refined: Creative) -> list[str]:
        changes: list[str] = []
        if refined.headline != request.creative.headline:
            changes.append("Updated headline")
        if refined.body != request.creative.body:
            changes.append("Updated body")
        if refined.cta != request.creative.cta:
            changes.append("Updated CTA")
        if (request.creative.image_prompt or "") != refined.image_prompt:
            changes.append("Updated image prompt")
        return changes or ["Kept the creative and confirmed constraints"]
