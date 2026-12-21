"""DSPy modules for generate, critique, and optimize.

Each module is a DSPy Predict program. The language model is a custom DSPy
engine that forwards the formatted prompt to the existing GeminiClient, so
mock, Vertex, and LiteLLM stay interchangeable.
"""

from __future__ import annotations

import asyncio
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import dspy
from dspy.lm15 import Message, Response, Usage

from app.llm.client import GeminiClient

logger = logging.getLogger("creative.dspy")


class GenerateCreatives(dspy.Signature):
    """Generate distinct advertising variants grounded in retrieved brand evidence."""

    brand_evidence: str = dspy.InputField(
        desc="Budgeted brand guidelines, tone examples, and past performance. Use (none) when retrieval is empty."
    )
    creative_brief: str = dspy.InputField(
        desc="Campaign objective, audience, inventory, constraints, and seed creatives."
    )
    variants: list[dict] = dspy.OutputField(
        desc="Creative variants with headline, body, cta, image_prompt, angle, and rationale."
    )


class CritiqueCreatives(dspy.Signature):
    """Score creative variants against retrieved brand evidence and the brief."""

    brand_evidence: str = dspy.InputField(
        desc="Budgeted brand guidelines, tone examples, and past performance. Use (none) when retrieval is empty."
    )
    creative_brief: str = dspy.InputField(desc="Campaign brief and performance constraints.")
    variants: str = dspy.InputField(desc="JSON list of variants to score.")
    scores: list[dict] = dspy.OutputField(
        desc="Scores with variant_id, overall, brand_fit, clarity, cta_strength, constraint_compliance, and notes."
    )


class OptimizeCreative(dspy.Signature):
    """Refine one creative using reviewer feedback and retrieved brand evidence."""

    brand_evidence: str = dspy.InputField(
        desc="Budgeted brand guidelines, tone examples, and past performance. Use (none) when retrieval is empty."
    )
    creative_brief: str = dspy.InputField(
        desc="Current creative, reviewer feedback, brief, and constraints."
    )
    headline: str = dspy.OutputField()
    body: str = dspy.OutputField()
    cta: str = dspy.OutputField()
    image_prompt: str = dspy.OutputField()
    angle: str = dspy.OutputField()
    rationale: str = dspy.OutputField()
    changes: list[str] = dspy.OutputField()


def _system_text(system: Any) -> str:
    if system is None:
        return ""
    if isinstance(system, str):
        return system
    if isinstance(system, tuple):
        return "".join(getattr(part, "text", str(part)) for part in system)
    return str(system)


def _user_text(request) -> str:
    parts: list[str] = []
    for message in request.messages:
        text = getattr(message, "text", "") or ""
        if text:
            parts.append(text)
    return "\n\n".join(parts)


def _response_for(request, payload: dict[str, Any]) -> Response:
    return Response(
        id=None,
        model=request.model,
        message=Message.assistant(json.dumps(payload, ensure_ascii=True)),
        finish_reason="stop",
        usage=Usage(),
    )


def _run_sync(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class GeminiEngine:
    """Sync DSPy engine that calls GeminiClient.complete_json."""

    def __init__(self, client: GeminiClient, purpose: str, tracker: "PromptTracker") -> None:
        self.client = client
        self.purpose = purpose
        self.tracker = tracker

    def complete(self, request):
        return _run_sync(self._complete(request))

    async def _complete(self, request) -> Response:
        system = _system_text(request.system)
        user = _user_text(request)
        self.tracker.record(system, user)
        logger.info("dspy gemini purpose=%s prompt_chars=%s", self.purpose, len(system) + len(user))
        payload = await self.client.complete_json(system=system, user=user, purpose=self.purpose)
        return _response_for(request, payload)

    def dump_state(self) -> dict[str, str]:
        return {"client": self.client.name, "purpose": self.purpose}

    @classmethod
    def load_state(cls, state):
        raise RuntimeError("GeminiEngine is reconstructed from the application Gemini client")


class AsyncGeminiEngine:
    """Async DSPy engine that calls GeminiClient.complete_json."""

    def __init__(self, client: GeminiClient, purpose: str, tracker: "PromptTracker") -> None:
        self.client = client
        self.purpose = purpose
        self.tracker = tracker

    async def complete(self, request) -> Response:
        system = _system_text(request.system)
        user = _user_text(request)
        self.tracker.record(system, user)
        logger.info("dspy gemini purpose=%s prompt_chars=%s", self.purpose, len(system) + len(user))
        payload = await self.client.complete_json(system=system, user=user, purpose=self.purpose)
        return _response_for(request, payload)

    def dump_state(self) -> dict[str, str]:
        return {"client": self.client.name, "purpose": self.purpose}

    @classmethod
    def load_state(cls, state):
        raise RuntimeError("AsyncGeminiEngine is reconstructed from the application Gemini client")


class PromptTracker:
    def __init__(self) -> None:
        self.last_prompt_chars = 0
        self.last_system = ""
        self.last_user = ""

    def record(self, system: str, user: str) -> None:
        self.last_system = system
        self.last_user = user
        self.last_prompt_chars = len(system) + len(user)


def build_gemini_lm(client: GeminiClient, purpose: str, tracker: PromptTracker) -> dspy.LM:
    return dspy.LM(
        f"custom/{client.name}-{purpose}",
        engine=GeminiEngine(client, purpose, tracker),
        async_engine=AsyncGeminiEngine(client, purpose, tracker),
        cache=False,
        num_retries=0,
    )


class CreativeDspyProgram:
    """Holds the generate, critique, and optimize DSPy modules for one Gemini client."""

    def __init__(self, gemini: GeminiClient) -> None:
        self.gemini = gemini
        self.generate_tracker = PromptTracker()
        self.critique_tracker = PromptTracker()
        self.optimize_tracker = PromptTracker()
        self.generate = dspy.Predict(GenerateCreatives)
        self.critique = dspy.Predict(CritiqueCreatives)
        self.optimize = dspy.Predict(OptimizeCreative)
        self.generate.set_lm(build_gemini_lm(gemini, "generate", self.generate_tracker))
        self.critique.set_lm(build_gemini_lm(gemini, "critique", self.critique_tracker))
        self.optimize.set_lm(build_gemini_lm(gemini, "optimize", self.optimize_tracker))
        self.adapter = dspy.JSONAdapter(use_native_function_calling=False)

    async def run_generate(self, *, brand_evidence: str, creative_brief: str):
        with dspy.context(adapter=self.adapter):
            return await self.generate.acall(
                brand_evidence=brand_evidence,
                creative_brief=creative_brief,
            )

    async def run_critique(self, *, brand_evidence: str, creative_brief: str, variants: str):
        with dspy.context(adapter=self.adapter):
            return await self.critique.acall(
                brand_evidence=brand_evidence,
                creative_brief=creative_brief,
                variants=variants,
            )

    async def run_optimize(self, *, brand_evidence: str, creative_brief: str):
        with dspy.context(adapter=self.adapter):
            return await self.optimize.acall(
                brand_evidence=brand_evidence,
                creative_brief=creative_brief,
            )
