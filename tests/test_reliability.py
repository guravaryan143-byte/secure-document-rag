"""Failure isolation: one bad document or one failed dependency must not take the app down."""
import asyncio
import json

import pytest

from app.rag.embeddings import HashEmbedder
from app.rag.generator import parse_model_output
from app.rag.prompts import REFUSAL
from app.rag.vectorstore import VectorStore
from app.services.db import Database
from app.utils.errors import UpstreamError, VectorStoreError
from fakes import make_pdf, REPORT_PAGES


def _code(r):
    return r.json()["error"]["code"]


@pytest.mark.parametrize("kind,status,code", [("timeout", 504, "UPSTREAM_TIMEOUT"), ("rate_limited", 503, "UPSTREAM_BUSY"),
                                              ("unavailable", 502, "UPSTREAM_ERROR"), ("auth", 502, "UPSTREAM_ERROR")])
def test_llm_failures_become_safe_errors(ctx, kind, status, code):
    h = ctx.register()
    ctx.upload_report(h)
    ctx.llm.handler = lambda s, u: (_ for _ in ()).throw(UpstreamError(kind, 500, "openai"))
    r = ctx.ask(h, "What was the revenue growth in 2025?")
    assert r.status_code == status and _code(r) == code
    assert "openai" not in r.text.lower() and "Traceback" not in r.text
    assert ctx.client.get("/api/health").status_code == 200  # still serving


def test_malformed_model_output_is_retried_once_then_fails_safely(ctx):
    h = ctx.register()
    ctx.upload_report(h)
    ctx.llm.raw("Sure! The revenue went up.")  # not JSON, twice
    r = ctx.ask(h, "What was the revenue growth in 2025?")
    assert r.status_code == 502 and len(ctx.llm.calls) == 2


def test_malformed_then_valid_output_succeeds(ctx):
    h = ctx.register()
    ctx.upload_report(h)
    replies = iter(["not json", json.dumps({"answer": "Up 18%.", "support": "explicit", "used_sources": [1]})])
    ctx.llm.handler = lambda s, u: next(replies)
    body = ctx.ask(h, "What was the revenue growth in 2025?").json()
    assert body["answered"] and body["answer"] == "Up 18%."


def test_model_output_parsing_is_tolerant_but_strict_about_shape():
    good = '{"answer": "A", "support": "explicit", "used_sources": [1, 2]}'
    for raw in (good, f"```json\n{good}\n```", f"Here you go: {good} Hope that helps!"):
        assert parse_model_output(raw).used_sources == [1, 2]
    for raw in ("", "plain text", '{"answer": "A"}', '{"answer": "A", "support": "definitely", "used_sources": []}'):
        assert parse_model_output(raw) is None


def test_query_time_embedding_failure_is_a_safe_502(make_ctx):
    class Failing(HashEmbedder):
        broken = False

        async def embed_query(self, text):
            if Failing.broken:
                raise UpstreamError("unavailable", 503, "gemini-embeddings")
            return await super().embed_query(text)

    ctx = make_ctx(embedder=Failing())
    h = ctx.register()
    ctx.upload_report(h)
    Failing.broken = True
    r = ctx.ask(h, "What was the revenue growth in 2025?")
    assert r.status_code == 502 and "embedding service" in r.json()["error"]["message"] and "gemini" not in r.text.lower()


def test_one_failed_document_does_not_affect_others(make_ctx):
    class Flaky(HashEmbedder):
        calls = 0

        async def embed_documents(self, texts):
            Flaky.calls += 1
            if Flaky.calls == 1:
                raise UpstreamError("unavailable", 503, "gemini-embeddings")
            return await super().embed_documents(texts)

    ctx = make_ctx(embedder=Flaky())
    h = ctx.register()
    assert ctx.upload(h, make_pdf(REPORT_PAGES), "first.pdf").status_code == 202
    assert ctx.upload(h, make_pdf(REPORT_PAGES), "second.pdf").status_code == 202
    docs = {d["filename"]: d for d in ctx.client.get("/api/documents", headers=h).json()["documents"]}
    assert docs["first.pdf"]["status"] == "failed" and docs["second.pdf"]["status"] == "ready"
    assert "embedding service" in docs["first.pdf"]["error"] and "Upstream" not in docs["first.pdf"]["error"]
    uid = ctx.client.get("/api/auth/me", headers=h).json()["id"]
    assert ctx.app.state.services.vectors.list_chunk_locations(uid, docs["first.pdf"]["id"]) == []  # no orphaned vectors
    assert ctx.ask(h, "What was the revenue growth in 2025?").status_code == 200


def test_vector_database_failure_during_indexing_marks_document_failed(ctx):
    h = ctx.register()

    def broken(*a, **k):
        raise VectorStoreError("disk full at /data/chroma")

    ctx.app.state.services.vectors.add_chunks = broken
    ctx.upload_report(h)
    doc = ctx.client.get("/api/documents", headers=h).json()["documents"][0]
    assert doc["status"] == "failed" and "index" in doc["error"] and "/data" not in doc["error"]
    assert ctx.client.get("/api/health").status_code == 200


def test_stale_processing_documents_are_failed_on_startup(tmp_path):
    db = Database(tmp_path / "x.db")
    user = db.create_user("alice", "hash")
    doc = db.create_document(user_id=user.id, filename="a.pdf", file_type="pdf", size_bytes=1, pages=1)
    assert db.fail_stale_processing() == 1
    after = db.get_document(user.id, doc.id)
    assert after.status == "failed" and "restart" in after.error


def test_vector_store_refuses_a_different_embedding_model(tmp_path):
    VectorStore(tmp_path / "chroma", "gemini:model-a")
    with pytest.raises(VectorStoreError):
        VectorStore(tmp_path / "chroma", "openai:model-b")
    VectorStore(tmp_path / "chroma", "gemini:model-a")  # same model reopens fine


def test_sql_injection_attempts_are_inert(ctx):
    ctx.register("alice")
    r = ctx.client.post("/api/auth/login", json={"username": "alice' OR '1'='1", "password": "x' OR '1'='1"})
    assert r.status_code == 401
    h = ctx.register("bobby")
    assert ctx.client.delete("/api/documents/00000000-0000-0000-0000-000000000000' OR 1=1 --", headers=h).status_code == 422
