"""Provider adapters tested against a mocked HTTP transport: request shape, key placement, retries."""
import asyncio
import json

import httpx
import pytest

from app.rag.embeddings import GeminiEmbedder, OpenAIEmbedder
from app.rag.llm import AnthropicLLM, GeminiLLM, OpenAILLM
from app.utils.errors import UpstreamError
from conftest import SENTINEL_KEY, make_settings


def run(coro):
    return asyncio.run(coro)


def client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_openai_llm_request_shape_and_key_placement(tmp_path):
    seen = {}

    def handler(req: httpx.Request):
        seen.update(url=str(req.url), auth=req.headers.get("authorization"), body=json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})

    s = make_settings(tmp_path, llm_provider="openai")

    async def go():
        async with client(handler) as c:
            return await OpenAILLM(c, s).complete("SYS", "USER")

    assert run(go()) == "hello"
    assert seen["url"] == "https://api.openai.com/v1/chat/completions" and seen["auth"] == f"Bearer {SENTINEL_KEY}"
    assert [m["role"] for m in seen["body"]["messages"]] == ["system", "user"] and seen["body"]["model"] == "test-model"
    assert SENTINEL_KEY not in seen["url"] and SENTINEL_KEY not in json.dumps(seen["body"])


def test_gemini_llm_key_is_in_header_not_url(tmp_path):
    seen = {}

    def handler(req):
        seen.update(url=str(req.url), key=req.headers.get("x-goog-api-key"), body=json.loads(req.content))
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "thinking", "thought": True}, {"text": "a"}, {"text": "b"}]}}]},
        )

    s = make_settings(tmp_path, llm_provider="gemini", llm_model="gemini-test")

    async def go():
        async with client(handler) as c:
            return await GeminiLLM(c, s).complete("SYS", "USER")

    assert run(go()) == "ab"
    assert seen["url"].endswith("/models/gemini-test:generateContent") and SENTINEL_KEY not in seen["url"]
    assert seen["key"] == SENTINEL_KEY and seen["body"]["systemInstruction"]["parts"][0]["text"] == "SYS"


def test_anthropic_llm_request_shape(tmp_path):
    seen = {}

    def handler(req):
        seen.update(headers=req.headers, body=json.loads(req.content))
        return httpx.Response(200, json={"content": [{"type": "text", "text": "hi"}]})

    s = make_settings(tmp_path, llm_provider="anthropic", llm_model="some-model")

    async def go():
        async with client(handler) as c:
            return await AnthropicLLM(c, s).complete("SYS", "USER")

    assert run(go()) == "hi"
    assert seen["headers"]["x-api-key"] == SENTINEL_KEY and "anthropic-version" in seen["headers"]
    assert seen["body"]["system"] == "SYS" and seen["body"]["messages"] == [{"role": "user", "content": "USER"}]


def test_embedders_batch_and_keep_order(tmp_path):
    calls = []

    def openai_handler(req):
        inputs = json.loads(req.content)["input"]
        calls.append(len(inputs))
        data = [{"index": i, "embedding": [float(len(t)), 0.0]} for i, t in enumerate(inputs)][::-1]  # shuffled on purpose
        return httpx.Response(200, json={"data": data})

    s = make_settings(tmp_path, embedding_provider="openai", embedding_model="emb", embedding_batch_size=2)

    async def go():
        async with client(openai_handler) as c:
            return await OpenAIEmbedder(c, s).embed_documents(["a", "bb", "ccc", "dddd", "eeeee"])

    vectors = run(go())
    assert calls == [2, 2, 1] and [v[0] for v in vectors] == [1.0, 2.0, 3.0, 4.0, 5.0]

    def gem_handler(req):
        body = json.loads(req.content)
        assert req.headers["x-goog-api-key"] == SENTINEL_KEY and body["requests"][0]["taskType"] == "RETRIEVAL_QUERY"
        return httpx.Response(200, json={"embeddings": [{"values": [0.1, 0.2]}]})

    s = make_settings(tmp_path, embedding_provider="gemini", embedding_model="gem", llm_provider="gemini")  # key falls back to LLM key

    async def go2():
        async with client(gem_handler) as c:
            return await GeminiEmbedder(c, s).embed_query("q")

    assert run(go2()) == [0.1, 0.2]


def test_modern_embedding_models_send_configured_dimensions(tmp_path):
    seen_openai = {}
    seen_gemini = {}

    def oai(req):
        seen_openai.update(json.loads(req.content))
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.5] * 1024}]})

    def gem(req):
        seen_gemini.update(json.loads(req.content))
        return httpx.Response(200, json={"embeddings": [{"values": [3.0, 4.0] + [0.0] * 1022}]})

    so = make_settings(tmp_path, embedding_provider="openai", embedding_model="text-embedding-3-small", embedding_dim=1024)
    sg = make_settings(tmp_path, embedding_provider="gemini", embedding_model="gemini-embedding-001", embedding_dim=1024, llm_provider="gemini")

    async def go():
        async with client(oai) as co, client(gem) as cg:
            ov = await OpenAIEmbedder(co, so).embed_query("hello")
            gv = await GeminiEmbedder(cg, sg).embed_query("hello")
            return ov, gv

    ov, gv = run(go())
    assert seen_openai["dimensions"] == 1024 and len(ov) == 1024
    assert seen_gemini["requests"][0]["outputDimensionality"] == 1024
    assert round(gv[0], 3) == 0.6 and round(gv[1], 3) == 0.8  # truncated embeddings are L2-normalized


def test_blank_optional_numeric_setting_uses_default(tmp_path):
    from app.config import Settings

    s = Settings(
        _env_file=None,
        data_dir=str(tmp_path),
        llm_max_output_tokens="",
    )
    assert s.llm_max_output_tokens == 1024


def test_gemini_api_key_and_jwt_secret_key_aliases(tmp_path):
    from app.config import Settings
    from pydantic import SecretStr

    s = Settings(
        _env_file=None,
        app_env="production",
        data_dir=str(tmp_path),
        allowed_hosts="app.example.com",
        cors_origins="https://app.example.com",
        database_url="postgresql://user:pass@db.example.com:5432/app",
        jwt_secret_key=SecretStr("j" * 40),
        llm_provider="gemini",
        llm_model="gemini-flash-lite-latest",
        gemini_api_key=SecretStr("AQ.test-SENTINEL-key-placeholder-0123456789"),
        embedding_provider="gemini",
        embedding_model="gemini-embedding-001",
    )
    assert s.jwt_secret.get_secret_value() == "j" * 40
    assert s.llm_api_key.get_secret_value() == "AQ.test-SENTINEL-key-placeholder-0123456789"
    assert s.effective_embedding_api_key.get_secret_value() == "AQ.test-SENTINEL-key-placeholder-0123456789"
    assert s.problems() == []


def test_embedding_count_mismatch_is_a_bad_response(tmp_path):
    s = make_settings(tmp_path, embedding_provider="openai", embedding_model="emb")
    handler = lambda req: httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})

    async def go():
        async with client(handler) as c:
            await OpenAIEmbedder(c, s).embed_documents(["a", "b"])

    with pytest.raises(UpstreamError) as exc:
        run(go())
    assert exc.value.kind == "bad_response"


def _llm_with(tmp_path, responses):
    """Returns (call_fn, hit_counter). `responses` is a list of httpx.Response or exceptions, consumed in order."""
    hits = []

    def handler(req):
        hits.append(1)
        item = responses[min(len(hits) - 1, len(responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return item

    s = make_settings(tmp_path, llm_provider="openai", llm_max_retries=2)

    async def call():
        async with client(handler) as c:
            return await OpenAILLM(c, s).complete("s", "u")

    return call, hits


OK = lambda: httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})


def test_transient_errors_are_retried_then_succeed(tmp_path):
    call, hits = _llm_with(tmp_path, [httpx.Response(503), httpx.Response(429, headers={"retry-after": "0"}), OK()])
    assert run(call()) == "ok" and len(hits) == 3


@pytest.mark.parametrize("status,kind", [(401, "auth"), (403, "auth"), (400, "bad_request"), (404, "bad_request")])
def test_permanent_errors_are_not_retried(tmp_path, status, kind):
    call, hits = _llm_with(tmp_path, [httpx.Response(status, json={"error": "nope"})])
    with pytest.raises(UpstreamError) as exc:
        run(call())
    assert exc.value.kind == kind and len(hits) == 1


def test_retries_are_bounded(tmp_path):
    call, hits = _llm_with(tmp_path, [httpx.Response(503)])
    with pytest.raises(UpstreamError) as exc:
        run(call())
    assert exc.value.kind == "unavailable" and len(hits) == 3  # 1 try + 2 retries, never infinite


def test_timeouts_and_connection_errors_map_to_upstream_errors(tmp_path):
    call, hits = _llm_with(tmp_path, [httpx.ReadTimeout("slow")])
    with pytest.raises(UpstreamError) as exc:
        run(call())
    assert exc.value.kind == "timeout" and len(hits) == 3
    call, _ = _llm_with(tmp_path, [httpx.ConnectError("down")])
    with pytest.raises(UpstreamError) as exc:
        run(call())
    assert exc.value.kind == "unavailable"


def test_non_json_or_unexpected_shape_is_bad_response(tmp_path):
    for resp in (httpx.Response(200, text="<html>oops</html>"), httpx.Response(200, json={"unexpected": True})):
        call, _ = _llm_with(tmp_path, [resp])
        with pytest.raises(UpstreamError) as exc:
            run(call())
        assert exc.value.kind == "bad_response"
