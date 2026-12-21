"""FastAPI application entrypoint."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.agent.generation import CreativeGenerationAgent
from app.agent.optimization import CreativeOptimizationAgent
from app.api.generate import router
from app.config import Settings, get_settings
from app.llm.client import build_gemini_client
from app.rag.embeddings import build_embedding_client
from app.rag.retrieval import BrandRetriever
from app.rag.store import load_brand_library

logger = logging.getLogger("creative")


def configure_logging(settings: Settings) -> None:
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def resolve_library_path(settings: Settings) -> Path:
    path = Path(settings.brand_library_path)
    if path.is_file():
        return path
    fallback = Path(__file__).resolve().parent.parent / "data" / "brand_library.json"
    return fallback


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings)
    embedder = build_embedding_client(settings)
    store = await load_brand_library(resolve_library_path(settings), embedder)
    retriever = BrandRetriever(store, embedder, top_k=settings.rag_top_k)
    gemini = build_gemini_client(settings)
    app.state.settings = settings
    app.state.store = store
    app.state.generation_agent = CreativeGenerationAgent(
        retriever,
        gemini,
        context_char_budget=settings.context_char_budget,
        max_variants=settings.max_variants,
    )
    app.state.optimization_agent = CreativeOptimizationAgent(
        retriever,
        gemini,
        context_char_budget=settings.context_char_budget,
    )
    logger.info(
        "creative agent ready gemini=%s embeddings=%s rag_store=%s documents=%s",
        settings.gemini_name,
        settings.embedding_name,
        settings.rag_store,
        len(store),
    )
    yield


app = FastAPI(
    title="Creative Generation and Optimization Agent",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router)


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    logger.info("validation error path=%s", request.url.path)
    return JSONResponse(status_code=422, content={"detail": exc.errors()})
