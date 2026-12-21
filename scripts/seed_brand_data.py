"""Load the sample brand library and print a generation result."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from app.agent.generation import CreativeGenerationAgent
from app.llm.client import MockGeminiClient
from app.models.schemas import GenerateRequest
from app.rag.embeddings import LocalHashEmbeddingClient
from app.rag.retrieval import BrandRetriever
from app.rag.store import load_brand_library


async def main() -> None:
    root = Path(__file__).resolve().parent.parent
    embedder = LocalHashEmbeddingClient()
    store = await load_brand_library(root / "data" / "brand_library.json", embedder)
    retriever = BrandRetriever(store, embedder, top_k=6)
    agent = CreativeGenerationAgent(retriever, MockGeminiClient())
    brief = json.loads((root / "tests" / "fixtures" / "brief.json").read_text(encoding="utf-8"))
    result = await agent.generate(GenerateRequest.model_validate(brief))
    print(f"documents={len(store)}")
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main())
