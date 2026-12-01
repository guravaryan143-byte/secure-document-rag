"""Embedding providers. Keys are read from server-side settings only and sent in HTTP headers
(never in URLs, so they cannot leak through access logs)."""
from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import httpx

from ..config import Settings
from ..utils.errors import UpstreamError
from ..utils.http import post_json

_MODEL_NAME = re.compile(r"^[A-Za-z0-9._\-]+$")


class Embedder(Protocol):
    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    async def embed_query(self, text: str) -> list[float]: ...


# ---------------------------------------------------------------------------
# Local hashing embedder: offline, deterministic, dependency-free. It matches on shared
# words (bag-of-words), NOT meaning. Use it for tests and offline development only.
# ---------------------------------------------------------------------------
_TOKEN = re.compile(r"\w+", re.UNICODE)
_STOP = frozenset(
    "a an the and or of to in on at for from by with is are was were be been it its this that these those as what "
    "which who whom how when where why do does did can could should would will shall may might about into over than "
    "then there their they them he she his her you your we our i not no tell me please".split()
)


class HashEmbedder:
    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in _TOKEN.findall(text.lower()):
            if token in _STOP:
                continue
            if len(token) > 3 and token.endswith("s"):
                token = token[:-1]
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            vec[int.from_bytes(digest[:4], "big") % self.dim] += 1.0 if digest[4] & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0:
            vec[-1], norm = 1.0, 1.0
        return [v / norm for v in vec]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def __repr__(self) -> str:
        return "HashEmbedder()"


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 0 else vec


class OpenAIEmbedder:
    def __init__(self, client: httpx.AsyncClient, settings: Settings) -> None:
        self.client, self.s = client, settings
        self.base = (settings.embedding_base_url or "https://api.openai.com/v1").rstrip("/")

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.s.embedding_batch_size):
            batch = texts[i : i + self.s.embedding_batch_size]
            payload: dict = {"model": self.s.embedding_model, "input": batch}
            if self.s.embedding_model.startswith("text-embedding-3"):
                payload["dimensions"] = self.s.embedding_dim
            data = await post_json(
                self.client, f"{self.base}/embeddings",
                headers={"Authorization": f"Bearer {self.s.effective_embedding_api_key.get_secret_value()}"},
                payload=payload,
                timeout=self.s.embedding_timeout_seconds, max_retries=self.s.llm_max_retries, provider="openai-embeddings",
            )
            try:
                rows = sorted(data["data"], key=lambda r: r["index"])
                vectors = [[float(x) for x in r["embedding"]] for r in rows]
            except (KeyError, TypeError, ValueError):
                raise UpstreamError("bad_response", provider="openai-embeddings") from None
            if len(vectors) != len(batch):
                raise UpstreamError("bad_response", provider="openai-embeddings")
            out.extend(vectors)
        return out

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(texts)

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text]))[0]

    def __repr__(self) -> str:
        return "OpenAIEmbedder()"


class GeminiEmbedder:
    BASE = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(self, client: httpx.AsyncClient, settings: Settings) -> None:
        if not _MODEL_NAME.match(settings.embedding_model):
            raise ValueError("EMBEDDING_MODEL contains invalid characters")
        self.client, self.s = client, settings

    async def _embed(self, texts: list[str], task: str) -> list[list[float]]:
        model = self.s.embedding_model
        supports_dim = model.startswith(("gemini-embedding-", "text-embedding-004"))
        out: list[list[float]] = []
        step = min(self.s.embedding_batch_size, 100)  # Gemini batch limit
        for i in range(0, len(texts), step):
            batch = texts[i : i + step]
            requests_payload = []
            for t in batch:
                item: dict = {"model": f"models/{model}", "content": {"parts": [{"text": t}]}, "taskType": task}
                if supports_dim:
                    item["outputDimensionality"] = self.s.embedding_dim
                requests_payload.append(item)
            data = await post_json(
                self.client, f"{self.BASE}/models/{model}:batchEmbedContents",
                headers={"x-goog-api-key": self.s.effective_embedding_api_key.get_secret_value()},
                payload={"requests": requests_payload},
                timeout=self.s.embedding_timeout_seconds, max_retries=self.s.llm_max_retries, provider="gemini-embeddings",
            )
            try:
                vectors = [
                    _l2_normalize([float(x) for x in e["values"]]) if supports_dim else [float(x) for x in e["values"]]
                    for e in data["embeddings"]
                ]
            except (KeyError, TypeError, ValueError):
                raise UpstreamError("bad_response", provider="gemini-embeddings") from None
            if len(vectors) != len(batch):
                raise UpstreamError("bad_response", provider="gemini-embeddings")
            out.extend(vectors)
        return out

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(texts, "RETRIEVAL_DOCUMENT")

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text], "RETRIEVAL_QUERY"))[0]

    def __repr__(self) -> str:
        return "GeminiEmbedder()"


def build_embedder(settings: Settings, client: httpx.AsyncClient) -> Embedder:
    if settings.embedding_provider == "local":
        return HashEmbedder(dim=settings.embedding_dim)
    if settings.embedding_provider == "openai":
        return OpenAIEmbedder(client, settings)
    return GeminiEmbedder(client, settings)
