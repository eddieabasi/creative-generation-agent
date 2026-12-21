import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

os.environ["APP_ENV"] = "test"
os.environ["GEMINI_PROVIDER"] = "mock"
os.environ["EMBEDDING_PROVIDER"] = "local"
os.environ["RAG_STORE"] = "memory"
os.environ["CREATIVE_API_TOKEN"] = ""
os.environ["BRAND_LIBRARY_PATH"] = str(
    Path(__file__).resolve().parent.parent / "data" / "brand_library.json"
)

from app.config import clear_settings_cache
from app.main import app

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def client():
    clear_settings_cache()
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def brief() -> dict:
    return json.loads((FIXTURES / "brief.json").read_text(encoding="utf-8"))


@pytest.fixture
def optimize_payload() -> dict:
    return json.loads((FIXTURES / "optimize.json").read_text(encoding="utf-8"))


@pytest.fixture
def expected_shape() -> dict:
    return json.loads((FIXTURES / "expected_shape.json").read_text(encoding="utf-8"))
