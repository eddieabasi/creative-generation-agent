"""HTTP routes for creative generation and optimization."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Header, HTTPException, Request

from app.models.schemas import (
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    OptimizeRequest,
    OptimizeResponse,
)

logger = logging.getLogger("creative.api")

router = APIRouter()


def require_api_token(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_token: str | None = Header(default=None, alias="X-Api-Token"),
) -> None:
    expected = request.app.state.settings.creative_api_token
    if not expected:
        return
    bearer = ""
    if authorization and authorization.lower().startswith("bearer "):
        bearer = authorization.split(" ", 1)[1].strip()
    provided = bearer or (x_api_token or "")
    if provided != expected:
        raise HTTPException(status_code=401, detail="Invalid API token")


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    settings = request.app.state.settings
    store = request.app.state.store
    return HealthResponse(
        status="ok",
        gemini=settings.gemini_name,
        embeddings=settings.embedding_name,
        rag_store=settings.rag_store,
        brand_documents=len(store),
        prompt_layer="templates",
    )


@router.post("/generate", response_model=GenerateResponse, dependencies=[Depends(require_api_token)])
async def generate(payload: GenerateRequest, request: Request) -> GenerateResponse:
    try:
        return await request.app.state.generation_agent.generate(payload)
    except ValueError as exc:
        logger.warning("generate rejected: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/optimize", response_model=OptimizeResponse, dependencies=[Depends(require_api_token)])
@router.post("/iterate", response_model=OptimizeResponse, dependencies=[Depends(require_api_token)])
async def optimize(payload: OptimizeRequest, request: Request) -> OptimizeResponse:
    try:
        return await request.app.state.optimization_agent.optimize(payload)
    except ValueError as exc:
        logger.warning("optimize rejected: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
