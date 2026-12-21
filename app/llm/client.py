"""Mockable Gemini clients for generation, critique, and optimization."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Protocol

logger = logging.getLogger("creative.llm")

JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


class GeminiClient(Protocol):
    name: str

    async def complete_json(self, *, system: str, user: str, purpose: str) -> dict[str, Any]:
        ...


def parse_json_payload(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        stripped = stripped.replace("json", "", 1).strip()
    try:
        payload = json.loads(stripped)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        match = JSON_BLOCK.search(stripped)
        if match:
            payload = json.loads(match.group(0))
            if isinstance(payload, dict):
                return payload
    raise ValueError("Model response was not valid JSON")


class MockGeminiClient:
    """Deterministic stand-in used by local runs and tests."""

    name = "mock-gemini"

    async def complete_json(self, *, system: str, user: str, purpose: str) -> dict[str, Any]:
        logger.info("mock gemini purpose=%s prompt_chars=%s", purpose, len(system) + len(user))
        if purpose == "generate":
            return self._generate(user)
        if purpose == "critique":
            return self._critique(user)
        if purpose == "optimize":
            return self._optimize(user)
        raise ValueError(f"Unknown mock purpose: {purpose}")

    def _variant_count(self, user: str) -> int:
        match = re.search(r"variant_count:\s*(\d+)", user)
        if not match:
            return 3
        return max(1, min(5, int(match.group(1))))

    def _inventory(self, user: str) -> str:
        match = re.search(r"inventory_type:\s*(\S+)", user)
        return match.group(1) if match else "paid_social"

    def _generate(self, user: str) -> dict[str, Any]:
        count = self._variant_count(user)
        inventory = self._inventory(user)
        catalog = [
            {
                "headline": "Wet rock, steady foot.",
                "body": "Trail outsole bite for dawn loops on wet granite. Pack light and start before the city wakes.",
                "cta": "Shop trail shoes",
                "image_prompt": "Close crop of a trail shoe on wet granite at dawn, overcast rim light, readable logo, no faces.",
                "angle": "product-proof",
                "rationale": "Matches the past paid social winner that named traction and weather.",
            },
            {
                "headline": "Before the city wakes.",
                "body": "A 280g trail shoe for urban runners who train early. Grip holds when the path is still wet.",
                "cta": "See the fit",
                "image_prompt": "Urban trailhead at dawn, runner from behind, shoe in foreground, natural light, no studio fashion.",
                "angle": "time-of-day",
                "rationale": "Uses the approved dawn tone and the core audience habit of early training.",
            },
            {
                "headline": "Packs into the bottle pocket.",
                "body": "Weather-ready layer and shoe pairing for road-to-trail commutes. Specific kit, no hype.",
                "cta": "Build the kit",
                "image_prompt": "Trail shell packed beside a running bottle, muted daylight, product-first crop.",
                "angle": "use-case",
                "rationale": "Follows brand voice: concrete pack weight and commute use, not motivation slogans.",
            },
            {
                "headline": "Grip for wet granite.",
                "body": "Search-ready line with the product noun first and a material claim the brand already approved.",
                "cta": "Shop now",
                "image_prompt": "Product still of outsole lugs on granite, sharp texture, neutral background.",
                "angle": "search-clarity",
                "rationale": "Search winners named the use case and a material instead of brand-only copy.",
            },
            {
                "headline": "Thirty-day trail fit.",
                "body": "Try the shoe on real loops. If the fit fails on trail, send it back. Proof over slogans.",
                "cta": "Try the trail fit",
                "image_prompt": "Worn trail shoe after a wet loop, honest mud detail, overcast light.",
                "angle": "offer-proof",
                "rationale": "Reuses the 30-day trail fit guarantee from the past winning social body.",
            },
        ]
        if inventory == "search":
            catalog[0]["headline"] = "Trail shoes, wet-rock grip"
            catalog[0]["body"] = "Outsole bite for wet granite. Product noun first."
        return {"variants": catalog[:count]}

    def _critique(self, user: str) -> dict[str, Any]:
        variant_lines = re.findall(r"- ((?:v|opt-)\d+):\s*(.*)", user)
        if not variant_lines:
            variant_lines = [("v1", user)]
        scores = []
        for index, (variant_id, variant_text) in enumerate(variant_lines):
            base = 88 - index * 4
            notes = "Specific product proof and brand-safe language."
            if "beast" in variant_text.lower():
                base = 41
                notes = "Hype language matches the underperforming past creative."
            scores.append(
                {
                    "variant_id": variant_id,
                    "overall": base,
                    "brand_fit": min(100, base + 3),
                    "clarity": min(100, base + 1),
                    "cta_strength": max(0, base - 2),
                    "constraint_compliance": 92,
                    "notes": notes,
                }
            )
        return {"scores": scores}

    def _optimize(self, user: str) -> dict[str, Any]:
        headline = "Wet rock, steady foot."
        body = "Trail outsole bite for dawn loops. The fit guarantee stays, and the claim stays specific."
        cta = "Shop trail shoes"
        image_prompt = "Close crop of a trail shoe on wet granite at dawn, readable logo, no faces."
        changes = ["Tightened the headline to product proof", "Removed hype if present"]
        feedback_match = re.search(r"feedback:\s*(.*)", user)
        feedback = feedback_match.group(1).lower() if feedback_match else ""
        if "cta" in feedback or "call to action" in feedback:
            cta = "See trail fit"
            changes.append("Made the CTA more specific")
        if "shorter" in feedback or "character" in feedback:
            body = "Outsole bite for wet dawn loops. Specific, calm, and short."
            changes.append("Shortened the body to the brief limit")
        return {
            "headline": headline,
            "body": body,
            "cta": cta,
            "image_prompt": image_prompt,
            "angle": "product-proof",
            "rationale": "Moved the line toward the past winning traction creative.",
            "changes": changes,
        }


class VertexGeminiClient:
    name = "vertex-gemini"

    def __init__(self, project: str, location: str, model: str) -> None:
        if not project:
            raise RuntimeError("GOOGLE_CLOUD_PROJECT is required for Vertex Gemini")
        self.project = project
        self.location = location
        self.model = model

    async def complete_json(self, *, system: str, user: str, purpose: str) -> dict[str, Any]:
        from google import genai
        from google.genai import types

        logger.info("vertex gemini purpose=%s model=%s", purpose, self.model)
        client = genai.Client(vertexai=True, project=self.project, location=self.location)
        response = client.models.generate_content(
            model=self.model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=0.4,
                response_mime_type="application/json",
            ),
        )
        return parse_json_payload(response.text or "")


class LiteLLMGeminiClient:
    """LiteLLM gateway for Gemini. Used when GEMINI_PROVIDER=litellm."""

    name = "litellm-gemini"

    def __init__(self, model: str, project: str = "", location: str = "us-central1") -> None:
        self.model = model if "/" in model else f"vertex_ai/{model}"
        self.project = project
        self.location = location

    async def complete_json(self, *, system: str, user: str, purpose: str) -> dict[str, Any]:
        import litellm

        logger.info("litellm gemini purpose=%s model=%s", purpose, self.model)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.4,
            "response_format": {"type": "json_object"},
        }
        if self.project:
            kwargs["vertex_project"] = self.project
            kwargs["vertex_location"] = self.location
        response = await litellm.acompletion(**kwargs)
        content = response.choices[0].message.content or ""
        return parse_json_payload(content)


def build_gemini_client(settings) -> GeminiClient:
    if settings.gemini_provider == "vertex":
        return VertexGeminiClient(
            project=settings.google_cloud_project,
            location=settings.google_cloud_location,
            model=settings.gemini_model,
        )
    if settings.gemini_provider == "litellm":
        return LiteLLMGeminiClient(
            model=settings.gemini_model,
            project=settings.google_cloud_project,
            location=settings.google_cloud_location,
        )
    return MockGeminiClient()
