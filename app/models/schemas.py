"""Pydantic request and response models for creative generation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


InventoryType = Literal[
    "paid_social",
    "search",
    "display",
    "ctv",
    "native",
    "email",
]


class PerformanceConstraints(BaseModel):
    max_headline_chars: int = Field(default=40, ge=8, le=90)
    max_body_chars: int = Field(default=125, ge=20, le=500)
    forbidden_claims: list[str] = Field(default_factory=list)
    required_terms: list[str] = Field(default_factory=list)
    objective_metric: str | None = Field(
        default=None,
        description="Optional success metric such as ctr or cvr.",
    )


class SeedCreative(BaseModel):
    headline: str = Field(min_length=1, max_length=120)
    body: str = Field(min_length=1, max_length=600)
    cta: str = Field(min_length=1, max_length=40)
    image_prompt: str | None = Field(default=None, max_length=800)


class Creative(BaseModel):
    variant_id: str
    headline: str
    body: str
    cta: str
    image_prompt: str
    angle: str
    rationale: str


class CreativeScore(BaseModel):
    overall: float = Field(ge=0, le=100)
    brand_fit: float = Field(ge=0, le=100)
    clarity: float = Field(ge=0, le=100)
    cta_strength: float = Field(ge=0, le=100)
    constraint_compliance: float = Field(ge=0, le=100)
    notes: str


class RankedCreative(BaseModel):
    rank: int = Field(ge=1)
    creative: Creative
    score: CreativeScore | None = None


class ContextChunk(BaseModel):
    doc_id: str
    kind: str
    title: str
    score: float
    excerpt: str


class GenerateRequest(BaseModel):
    brand_id: str = Field(min_length=1, max_length=80)
    campaign_objective: str = Field(min_length=8, max_length=500)
    brand_voice: str | None = Field(default=None, max_length=800)
    target_audience: str = Field(min_length=4, max_length=400)
    inventory_type: InventoryType
    performance_constraints: PerformanceConstraints = Field(
        default_factory=PerformanceConstraints
    )
    seed_creatives: list[SeedCreative] = Field(default_factory=list, max_length=5)
    variant_count: int = Field(default=3, ge=1, le=5)
    score_variants: bool = True

    @field_validator("brand_id")
    @classmethod
    def normalize_brand_id(cls, value: str) -> str:
        return value.strip().lower()


class GenerateResponse(BaseModel):
    request_id: str
    brand_id: str
    variants: list[RankedCreative]
    recommended_variant_id: str
    explanation: str
    context_used: list[ContextChunk]
    model: str
    prompt_chars: int


class OptimizeRequest(BaseModel):
    brand_id: str = Field(min_length=1, max_length=80)
    campaign_objective: str = Field(min_length=8, max_length=500)
    target_audience: str = Field(min_length=4, max_length=400)
    inventory_type: InventoryType
    creative: SeedCreative
    feedback: str = Field(min_length=4, max_length=800)
    brand_voice: str | None = Field(default=None, max_length=800)
    performance_constraints: PerformanceConstraints = Field(
        default_factory=PerformanceConstraints
    )

    @field_validator("brand_id")
    @classmethod
    def normalize_brand_id(cls, value: str) -> str:
        return value.strip().lower()


class OptimizeResponse(BaseModel):
    request_id: str
    brand_id: str
    original: SeedCreative
    refined: Creative
    changes: list[str]
    score: CreativeScore | None = None
    explanation: str
    context_used: list[ContextChunk]
    model: str


class HealthResponse(BaseModel):
    status: str
    gemini: str
    embeddings: str
    rag_store: str
    brand_documents: int
    prompt_layer: str
