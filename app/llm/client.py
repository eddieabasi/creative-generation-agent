"""Mockable Gemini clients for generation, critique, and optimization."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Protocol

logger = logging.getLogger("creative.llm")

JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)
DSPY_FIELD = re.compile(
    r"\[\[ ## (?P<name>\w+) ## \]\]\n(?P<value>.*?)(?=\n\[\[ ## |\nRespond with|\Z)",
    re.DOTALL,
)
EVIDENCE_META = re.compile(r"\[[^\]]+\]|score=\S+")
WORD = re.compile(r"[A-Za-z0-9']+")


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


def dspy_field(user: str, name: str) -> str:
    for match in DSPY_FIELD.finditer(user):
        if match.group("name") == name:
            return match.group("value").strip()
    return ""


def has_brand_evidence(evidence: str) -> bool:
    text = evidence.strip()
    return bool(text) and text != "(none)"


def grounding_phrase(evidence: str, word_count: int = 5) -> str:
    excerpts: list[str] = []
    for line in evidence.splitlines():
        excerpts.append(line.split(": ", 1)[1] if ": " in line else line)
    cleaned = EVIDENCE_META.sub(" ", " ".join(excerpts) or evidence)
    words = [word for word in WORD.findall(cleaned) if len(word) > 2]
    if not words:
        return "retrieved brand evidence"
    return " ".join(words[:word_count])


class MockGeminiClient:
    """Deterministic stand-in used by local runs and tests.

    Generate, critique, and optimize all read retrieved brand evidence from the
    DSPy prompt. Changing or removing that evidence changes the creative text
    and the critic notes.
    """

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

    def _evidence(self, user: str) -> str:
        evidence = dspy_field(user, "brand_evidence")
        if evidence:
            return evidence
        match = re.search(
            r"Retrieved brand evidence:\n(.*?)(?:\n\nCreative brief:|\Z)",
            user,
            re.DOTALL,
        )
        return match.group(1).strip() if match else "(none)"

    def _brief(self, user: str) -> str:
        brief = dspy_field(user, "creative_brief")
        return brief or user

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
        evidence = self._evidence(user)
        brief = self._brief(user)
        variants = [self._grounded_variant(index, evidence, brief, inventory) for index in range(count)]
        return {"variants": variants}

    def _grounded_variant(
        self,
        index: int,
        evidence: str,
        brief: str,
        inventory: str,
    ) -> dict[str, str]:
        angles = ["product-proof", "time-of-day", "use-case", "search-clarity", "offer-proof"]
        angle = angles[index % len(angles)]
        if not has_brand_evidence(evidence):
            objective = ""
            match = re.search(r"campaign_objective:\s*(.*)", brief)
            if match:
                objective = match.group(1).strip()
            headline = "Brief-only product line"
            if inventory == "search":
                headline = "Brief-only search line"
            body = "No retrieved brand evidence. Copy written from the campaign brief only."
            return {
                "headline": headline,
                "body": body,
                "cta": "Learn more",
                "image_prompt": "Product-first photograph based on the brief, natural light, no brand archive cues.",
                "angle": angle,
                "rationale": "Generated from the campaign brief because retrieval returned no brand evidence.",
            }

        phrase = grounding_phrase(evidence, word_count=4 + index)
        headline = phrase[:40].rstrip(" ,.")
        if inventory == "search":
            headline = f"{phrase.split()[0]} {phrase}".strip()[:30].rstrip(" ,.")
        body = (
            f"{phrase}. Grounded in retrieved brand evidence for this brief, "
            "with concrete product proof and no hype."
        )
        return {
            "headline": headline or "Grounded brand line",
            "body": body,
            "cta": "Shop the proof",
            "image_prompt": (
                f"Product-first crop that reflects retrieved evidence: {phrase}. "
                "Natural light, readable logo, no faces required."
            ),
            "angle": angle,
            "rationale": f"Uses retrieved brand evidence phrase '{phrase}'.",
        }

    def _critique(self, user: str) -> dict[str, Any]:
        evidence = self._evidence(user)
        variants = self._parse_variants(user)
        scores = []
        grounded = has_brand_evidence(evidence)
        phrase = grounding_phrase(evidence) if grounded else ""
        evidence_tokens = {word.lower() for word in WORD.findall(evidence)} if grounded else set()
        for index, variant in enumerate(variants):
            variant_id = str(variant.get("variant_id") or f"v{index + 1}")
            variant_text = " ".join(
                str(variant.get(key, ""))
                for key in ("headline", "body", "cta", "image_prompt", "rationale")
            )
            overlap = len(evidence_tokens.intersection({word.lower() for word in WORD.findall(variant_text)}))
            if not grounded:
                base = 62 - index * 3
                notes = "No retrieved brand evidence; scored from the brief only."
                brand_fit = max(0, base - 8)
            else:
                base = min(96, 78 + min(overlap, 8) - index * 3)
                notes = (
                    f"Compared with retrieved brand evidence '{phrase}'. "
                    f"Overlap tokens: {overlap}."
                )
                brand_fit = min(100, base + 3)
            if "beast" in variant_text.lower():
                base = 41
                notes = (
                    "Hype language conflicts with retrieved brand evidence."
                    if grounded
                    else "Hype language is weak even without retrieved brand evidence."
                )
                brand_fit = 38
            scores.append(
                {
                    "variant_id": variant_id,
                    "overall": base,
                    "brand_fit": brand_fit,
                    "clarity": min(100, base + 1),
                    "cta_strength": max(0, base - 2),
                    "constraint_compliance": 92 if grounded else 80,
                    "notes": notes,
                }
            )
        return {"scores": scores}

    def _parse_variants(self, user: str) -> list[dict[str, Any]]:
        raw = dspy_field(user, "variants")
        if raw:
            try:
                payload = json.loads(raw)
                if isinstance(payload, list) and payload:
                    return [item for item in payload if isinstance(item, dict)]
            except json.JSONDecodeError:
                pass
        variant_lines = re.findall(r"- ((?:v|opt-)\d+):\s*(.*)", user)
        if variant_lines:
            return [
                {"variant_id": variant_id, "headline": text, "body": text, "cta": ""}
                for variant_id, text in variant_lines
            ]
        return [{"variant_id": "v1", "headline": user, "body": user, "cta": ""}]

    def _optimize(self, user: str) -> dict[str, Any]:
        evidence = self._evidence(user)
        brief = self._brief(user)
        feedback_match = re.search(r"feedback:\s*(.*)", brief)
        feedback = feedback_match.group(1).lower() if feedback_match else ""
        changes = ["Rewrote the creative from reviewer feedback"]
        if not has_brand_evidence(evidence):
            headline = "Brief-only refined line"
            body = "No retrieved brand evidence. Refined from reviewer feedback and the brief only."
            cta = "Learn more"
            image_prompt = "Product-first photograph based on the brief, no brand archive cues."
            rationale = "Optimized from feedback because retrieval returned no brand evidence."
            angle = "brief-only"
        else:
            phrase = grounding_phrase(evidence, word_count=5)
            headline = phrase[:40].rstrip(" ,.") or "Grounded refined line"
            body = (
                f"{phrase}. Refined with retrieved brand evidence and the reviewer feedback."
            )
            cta = "Shop the proof"
            image_prompt = f"Product-first crop grounded in retrieved evidence: {phrase}."
            rationale = f"Moved the line toward retrieved brand evidence '{phrase}'."
            angle = "product-proof"
            changes.append("Grounded the rewrite in retrieved brand evidence")
        if "cta" in feedback or "call to action" in feedback:
            cta = "See trail fit" if has_brand_evidence(evidence) else "See the brief"
            changes.append("Made the CTA more specific")
        if "shorter" in feedback or "character" in feedback:
            body = (
                f"{grounding_phrase(evidence, word_count=4)}. Short, specific, and grounded."
                if has_brand_evidence(evidence)
                else "Short brief-only line with no retrieved brand evidence."
            )
            changes.append("Shortened the body to the brief limit")
        return {
            "headline": headline,
            "body": body,
            "cta": cta,
            "image_prompt": image_prompt,
            "angle": angle,
            "rationale": rationale,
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
