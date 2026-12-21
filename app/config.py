"""Application configuration loaded from the environment or Secret Manager."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: Literal["local", "production", "test"] = "local"
    log_level: str = "INFO"

    gemini_provider: Literal["mock", "vertex", "litellm"] = "mock"
    embedding_provider: Literal["local", "vertex"] = "local"
    rag_store: Literal["memory"] = "memory"

    host: str = "0.0.0.0"
    port: int = 8080

    google_cloud_project: str = ""
    google_cloud_project_secret: str = ""
    google_cloud_location: str = "us-central1"
    gemini_model: str = "gemini-2.5-flash"
    embedding_model: str = "text-embedding-005"

    rag_top_k: int = 6
    context_char_budget: int = 6000
    max_variants: int = 5

    creative_api_token: str = ""
    creative_api_token_secret: str = ""

    brand_library_path: str = "data/brand_library.json"

    @field_validator("log_level")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        return value.upper()

    @property
    def gemini_name(self) -> str:
        if self.gemini_provider == "vertex":
            return "vertex-gemini"
        if self.gemini_provider == "litellm":
            return "litellm-gemini"
        return "mock-gemini"

    @property
    def embedding_name(self) -> str:
        return "vertex-embeddings" if self.embedding_provider == "vertex" else "local-hash"


@lru_cache
def get_settings() -> Settings:
    return resolve_secrets(Settings())


def clear_settings_cache() -> None:
    get_settings.cache_clear()


def resolve_secrets(settings: Settings) -> Settings:
    updates: dict[str, str] = {}
    if not settings.creative_api_token and settings.creative_api_token_secret:
        updates["creative_api_token"] = read_secret(settings.creative_api_token_secret)
    if not settings.google_cloud_project and settings.google_cloud_project_secret:
        updates["google_cloud_project"] = read_secret(settings.google_cloud_project_secret)
    if updates:
        settings = settings.model_copy(update=updates)

    if settings.app_env == "production" and settings.gemini_provider != "mock":
        if not settings.google_cloud_project:
            raise RuntimeError("GOOGLE_CLOUD_PROJECT is required for Vertex AI in production")
    if settings.app_env == "production" and not settings.creative_api_token:
        raise RuntimeError("CREATIVE_API_TOKEN is required in production")
    return settings


def read_secret(resource_name: str) -> str:
    from google.cloud import secretmanager

    client = secretmanager.SecretManagerServiceClient()
    response = client.access_secret_version(request={"name": resource_name})
    return response.payload.data.decode("utf-8")
