"""Headers, CORS, methods, config validation, safe errors, logging hygiene, secret scanning."""
import logging
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import ConfigError, Settings
from app.main import create_app
from app.utils.errors import UpstreamError, VectorStoreError
from app.utils.logging import redact
from conftest import ROOT, SENTINEL_KEY, make_settings
from scripts.scan_secrets import scan


# Key-shaped fixtures are assembled at runtime so the repository secret scan sees no literal keys.
FAKE_OPENAI_KEY = "sk-" + "abcdefghijklmnopqrstuvwxyz123456"
FAKE_GOOGLE_KEY = "AIza" + "SyA1234567890abcdefghijklmnopqrstu"
FAKE_AQUA_GOOGLE_KEY = "AQ." + "Ab8TestSentinel1234567890abcdefghij"
FAKE_JWT = ".".join(["eyJ" + "hbGciOiJIUzI1NiJ9", "eyJ" + "zdWIiOiIxMjM0NTY3ODkwIn0", "abcdefghijklmnop"])


def _code(r):
    return r.json()["error"]["code"]


def test_security_headers_on_api_errors_and_static(ctx):
    for path in ("/api/health", "/api/documents", "/api/nope", "/"):
        r = ctx.client.get(path)
        assert r.headers["x-content-type-options"] == "nosniff", path
        assert r.headers["x-frame-options"] == "DENY" and r.headers["referrer-policy"] == "no-referrer", path
        csp = r.headers["content-security-policy"]
        assert "default-src 'self'" in csp and "frame-ancestors 'none'" in csp and "script-src 'self'" in csp, path
        assert "x-request-id" in r.headers
    assert ctx.client.get("/api/health").headers["cache-control"] == "no-store"
    assert "strict-transport-security" not in ctx.client.get("/api/health").headers  # HSTS only in production


def test_cors_allows_only_configured_origins(ctx):
    pre = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "authorization,content-type"}
    ok = ctx.client.options("/api/query", headers={"Origin": "http://localhost:5173", **pre})
    assert ok.status_code == 200 and ok.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "DELETE" in ok.headers["access-control-allow-methods"] and "PUT" not in ok.headers["access-control-allow-methods"]
    bad = ctx.client.options("/api/query", headers={"Origin": "https://evil.example", **pre})
    assert "access-control-allow-origin" not in bad.headers
    assert "access-control-allow-origin" not in ctx.client.get("/api/health", headers={"Origin": "https://evil.example"}).headers
    assert ok.headers.get("access-control-allow-credentials") is None


@pytest.mark.parametrize("method", ["put", "patch", "trace"])
def test_unneeded_http_methods_are_disabled(ctx, method):
    r = ctx.client.request(method.upper(), "/api/documents")
    assert r.status_code == 405 and "Allow" in r.headers


def test_wrong_method_on_known_route_is_405_json(ctx):
    r = ctx.client.delete("/api/health")
    assert r.status_code == 405 and _code(r) == "HTTP_405"


def test_unknown_host_header_is_rejected(ctx):
    assert ctx.client.get("/api/health", headers={"host": "evil.example"}).status_code == 400


def test_oversized_json_body_rejected(ctx):
    r = ctx.client.post("/api/query", headers=ctx.register(), content=b'{"question":"' + b"a" * 100_000 + b'"}',
                        )
    assert r.status_code == 413 and _code(r) == "REQUEST_TOO_LARGE"


def test_production_config_validation():
    bad = Settings(_env_file=None, app_env="production", cors_origins="*", allowed_hosts="*", embedding_provider="local")
    problems = " | ".join(bad.problems())
    for needle in ("DATABASE_URL", "JWT_SECRET", "CORS_ORIGINS", "ALLOWED_HOSTS", "EMBEDDING_PROVIDER=local", "LLM_API_KEY", "LLM_MODEL"):
        assert needle in problems
    good = Settings(_env_file=None, app_env="production", jwt_secret=SecretStr("j" * 40), cors_origins="https://app.example.com",
                    allowed_hosts="app.example.com", llm_model="m", llm_api_key=SecretStr("k" * 12), embedding_provider="openai",
                    embedding_model="e", embedding_api_key=SecretStr("k" * 12),
                    database_url="postgresql://user:pass@db.example.com:5432/app")
    assert good.problems() == []
    assert Settings(_env_file=None, llm_base_url="http://evil.example/v1").problems(check_embeddings=False)  # no plain-http endpoints


def test_missing_environment_variables_fail_fast_with_a_clear_message(tmp_path):
    settings = Settings(_env_file=None, app_env="production", data_dir=str(tmp_path))
    with pytest.raises(ConfigError) as exc, TestClient(create_app(settings)):
        pass
    assert "JWT_SECRET" in str(exc.value) and "LLM_API_KEY" in str(exc.value)


def test_production_mode_hardening(make_ctx, monkeypatch):
    import app.main as main_module

    class FakeDatabase:
        def ping(self): return None
        def close(self): return None

    class FakeVectors:
        def count(self): return 0
        def close(self): return None

    async def fake_lifespan_http_close():
        return None

    fake_http = SimpleNamespace(aclose=fake_lifespan_http_close)
    fake_services = SimpleNamespace(
        db=FakeDatabase(),
        vectors=FakeVectors(),
        limiter=SimpleNamespace(check=lambda key, limit, window_seconds=60.0: 0.0),
        http=fake_http,
        close=lambda: None,
        login_failures=SimpleNamespace(),
        index_semaphore=SimpleNamespace(),
        pool=None,
    )
    monkeypatch.setattr(main_module, "build_services", lambda *a, **k: fake_services)

    ctx = make_ctx(
        app_env="production",
        database_url="postgresql://user:pass@db.example.com:5432/app",
        embedding_provider="openai",
        embedding_model="m",
        embedding_api_key=SecretStr("k" * 12),
    )
    assert "max-age" in ctx.client.get("/api/health").headers["strict-transport-security"]
    assert ctx.client.get("/docs").status_code == 404 and ctx.client.get("/openapi.json").status_code == 404


def test_health_exposes_nothing_sensitive(ctx, tmp_path):
    r = ctx.client.get("/api/health")
    assert r.json() == {"status": "healthy", "service": "rag-api"}
    ready = ctx.client.get("/api/health/ready")
    assert ready.json()["status"] == "ready" and set(ready.json()["checks"].values()) == {"ok"}
    for text in (r.text, ready.text):
        assert SENTINEL_KEY not in text and str(tmp_path) not in text and "jwt" not in text.lower()


def test_configuration_status_never_exposes_secrets(ctx):
    r = ctx.client.get("/api/health/configuration")
    assert r.status_code == 200
    body = r.json()
    assert body["llm"] == "configured"
    assert body["embedding"] == "configured"
    assert body["provider"]["llm"] == "openai"
    assert SENTINEL_KEY not in r.text


def test_unexpected_errors_never_leak_internals(ctx, caplog):
    h = ctx.register()
    ctx.upload_report(h)

    def boom(*a, **k):
        raise RuntimeError("boom at /srv/secret/path with key " + FAKE_OPENAI_KEY)

    ctx.app.state.services.vectors.query = boom
    with caplog.at_level(logging.ERROR):
        r = ctx.ask(h, "What was the revenue growth in 2025?")
    assert r.status_code == 500 and _code(r) == "INTERNAL_ERROR"
    for leak in ("boom", "Traceback", "/srv/secret", FAKE_OPENAI_KEY, "RuntimeError"):
        assert leak not in r.text
    assert r.json()["error"]["request_id"] == r.headers["x-request-id"]  # support can correlate with server logs


def test_known_failures_map_to_safe_messages(ctx):
    h = ctx.register()
    ctx.upload_report(h)

    def fail(*a, **k):
        raise VectorStoreError("chroma exploded: /data/chroma/secret.sqlite3")

    ctx.app.state.services.vectors.query = fail
    r = ctx.ask(h, "What was the revenue growth in 2025?")
    assert r.status_code == 503 and _code(r) == "INDEX_UNAVAILABLE" and "chroma" not in r.text.lower()


def test_validation_errors_do_not_echo_submitted_values(ctx):
    r = ctx.client.post("/api/auth/register", json={"username": "alice", "password": "short-pw1"})
    assert r.status_code == 422 and "short-pw1" not in r.text
    assert ctx.client.post("/api/auth/login", content=b"{not json", headers={"content-type": "application/json"}).status_code == 422


def test_api_key_never_appears_in_responses_or_logs(ctx, caplog):
    """Test 1 (server side): a sentinel LLM key must not surface anywhere, even when the provider fails."""
    h = ctx.register()
    ctx.upload_report(h)
    seen = []
    ctx.llm.handler = lambda s, u: (_ for _ in ()).throw(UpstreamError("auth", 401, "openai"))
    with caplog.at_level(logging.DEBUG):
        responses = [ctx.ask(h, "What was the revenue growth in 2025?"), ctx.client.get("/api/documents", headers=h),
                     ctx.client.get("/api/health"), ctx.client.get("/api/auth/me", headers=h), ctx.client.get("/")]
    seen += [r.text for r in responses] + [str(r.headers) for r in responses] + [caplog.text, repr(ctx.settings), str(ctx.settings)]
    assert responses[0].status_code == 502 and _code(responses[0]) == "UPSTREAM_ERROR"
    assert all(SENTINEL_KEY not in blob for blob in seen)


def test_log_redaction():
    dirty = (f"key={FAKE_OPENAI_KEY} and {FAKE_GOOGLE_KEY} and {FAKE_AQUA_GOOGLE_KEY} and Bearer abcdefghijkl123456 "
             '{"password": "hunter2hunter2"} api_key=abc123def456ghi789 ' + FAKE_JWT)
    clean = redact(dirty)
    for secret in (FAKE_OPENAI_KEY, FAKE_GOOGLE_KEY, FAKE_AQUA_GOOGLE_KEY, FAKE_JWT, "abcdefghijkl123456", "hunter2hunter2", "abc123def456"):
        assert secret not in clean


def test_frontend_contains_no_secrets_and_never_calls_llm_providers():
    """Test 1 (client side): nothing sensitive can be found by reading the shipped JS/HTML/CSS."""
    for path in (ROOT / "frontend").iterdir():
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"api[_-]?key\s*[:=]", text, re.I), path.name
        for host in ("api.openai.com", "generativelanguage.googleapis.com", "api.anthropic.com"):
            assert host not in text, f"{path.name} talks to {host} directly"
    js = (ROOT / "frontend" / "app.js").read_text()
    assert not re.search(r"\.(inner|outer)HTML\s*=|insertAdjacentHTML|document\.write", js)  # no HTML injection sinks


def test_repository_secret_scan_is_clean():
    assert scan(ROOT) == []


def test_env_files_are_handled_safely():
    assert ".env" in (ROOT / ".gitignore").read_text().splitlines()
    for line in (ROOT / ".env.example").read_text().splitlines():
        name, sep, rest = line.partition("=")
        if sep and re.search(r"KEY|SECRET|PASSWORD|TOKEN", name):
            assert rest.split("#")[0].strip() == "", name


def test_static_hosting_cannot_escape_the_frontend_directory(ctx):
    for path in ("/..%2f..%2fbackend/app/config.py", "/%2e%2e/%2e%2e/backend/app/config.py", "/../backend/app/config.py"):
        r = ctx.client.get(path)
        assert "class Settings" not in r.text and r.status_code in (400, 404, 200)
    assert "Marginalia" in ctx.client.get("/").text
