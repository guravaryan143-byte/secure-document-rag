from __future__ import annotations

import os
import sys
from pathlib import Path
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.utils import http as http_utils  # noqa: E402
from fakes import FakeLLM, REPORT_PAGES, make_pdf  # noqa: E402

SENTINEL_KEY = "sk-test-SENTINEL-0123456789abcdef"


@pytest.fixture(autouse=True)
def _hermetic(monkeypatch):
    """Developer's real env vars / .env must never leak into tests; retries must not sleep."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setattr(http_utils, "BACKOFF_BASE_SECONDS", 0.0)


def make_settings(tmp_path: Path, **overrides) -> Settings:
    base = dict(
        app_env="test", data_dir=str(tmp_path / "data"), jwt_secret=SecretStr("t" * 48),
        llm_provider="openai", llm_model="test-model", llm_api_key=SecretStr(SENTINEL_KEY),
        embedding_provider="local", similarity_threshold=0.2, max_upload_mb=1,
        allowed_hosts="testserver,localhost", cors_origins="http://localhost:5173",
        rate_limit_auth_per_minute=1000, rate_limit_upload_per_minute=1000,
        rate_limit_query_per_minute=1000, rate_limit_default_per_minute=100000,
    )
    return Settings(_env_file=None, **{**base, **overrides})


@dataclass
class Ctx:
    client: TestClient
    llm: FakeLLM
    settings: Settings
    app: object

    def register(self, username: str = "alice", password: str = "correct-horse-battery") -> dict:
        r = self.client.post("/api/auth/register", json={"username": username, "password": password})
        assert r.status_code == 201, r.text
        return {"Authorization": f"Bearer {r.json()['access_token']}"}

    def upload(self, headers: dict, content: bytes, filename: str = "report.pdf", content_type: str = "application/pdf"):
        return self.client.post("/api/documents/upload", headers=headers, files={"file": (filename, content, content_type)})

    def upload_report(self, headers: dict, pages: list[str] | None = None, filename: str = "report.pdf") -> dict:
        r = self.upload(headers, make_pdf(pages or REPORT_PAGES), filename)
        assert r.status_code == 202, r.text
        return r.json()

    def ask(self, headers: dict, question: str, **extra):
        return self.client.post("/api/query", headers=headers, json={"question": question, **extra})


@pytest.fixture
def make_ctx(tmp_path):
    opened: list[TestClient] = []

    def factory(embedder=None, **overrides) -> Ctx:
        settings = make_settings(tmp_path, **overrides)
        llm = FakeLLM()
        app = create_app(settings, llm=llm, embedder=embedder)
        client = TestClient(app, base_url="http://testserver", raise_server_exceptions=False)
        client.__enter__()  # runs lifespan (builds services)
        opened.append(client)
        return Ctx(client, llm, settings, app)

    yield factory
    for client in opened:
        client.__exit__(None, None, None)


@pytest.fixture
def ctx(make_ctx) -> Ctx:
    return make_ctx()


@pytest.fixture
def report_pdf() -> bytes:
    return make_pdf(REPORT_PAGES)
