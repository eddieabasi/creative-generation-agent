"""Embedding providers for brand-library retrieval."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

TOKEN_RE = re.compile(r"[a-z0-9]+")


class EmbeddingClient(Protocol):
    name: str

    async def embed(self, texts: list[str]) -> list[list[float]]:
        ...


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def _stable_index(token: str, dim: int) -> int:
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    return int(digest, 16) % dim


def embed_local_text(text: str, dim: int = 128) -> list[float]:
    vector = [0.0] * dim
    tokens = tokenize(text)
    for token in tokens:
        vector[_stable_index(token, dim)] += 1.0
    for first, second in zip(tokens, tokens[1:], strict=False):
        vector[_stable_index(f"{first}_{second}", dim)] += 0.5
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


class LocalHashEmbeddingClient:
    """Deterministic local embeddings for tests and offline MVP runs."""

    name = "local-hash"

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [embed_local_text(text, self.dim) for text in texts]


class VertexEmbeddingClient:
    """Vertex AI text embeddings. Instantiated only when EMBEDDING_PROVIDER=vertex."""

    name = "vertex-embeddings"

    def __init__(self, project: str, location: str, model: str) -> None:
        if not project:
            raise RuntimeError("GOOGLE_CLOUD_PROJECT is required for Vertex embeddings")
        self.project = project
        self.location = location
        self.model = model

    async def embed(self, texts: list[str]) -> list[list[float]]:
        from google import genai

        client = genai.Client(vertexai=True, project=self.project, location=self.location)
        vectors: list[list[float]] = []
        for text in texts:
            response = client.models.embed_content(model=self.model, contents=text)
            embedding = response.embeddings[0].values
            vectors.append(list(embedding))
        return vectors


def build_embedding_client(settings) -> EmbeddingClient:
    if settings.embedding_provider == "vertex":
        return VertexEmbeddingClient(
            project=settings.google_cloud_project,
            location=settings.google_cloud_location,
            model=settings.embedding_model,
        )
    return LocalHashEmbeddingClient()
