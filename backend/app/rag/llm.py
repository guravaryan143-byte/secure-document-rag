"""LLM providers behind one tiny interface. Keys come from server-side settings and travel in
HTTP headers only. Each call has a hard timeout and retries only transient failures."""
from __future__ import annotations

import re
from typing import Protocol

import httpx

from ..config import Settings
from ..utils.errors import UpstreamError
from ..utils.http import post_json

_MODEL_NAME = re.compile(r"^[A-Za-z0-9._\-]+$")


class LLMClient(Protocol):
    async def complete(self, system: str, user: str) -> str: ...


class _Base:
    def __init__(self, client: httpx.AsyncClient, settings: Settings) -> None:
        if not _MODEL_NAME.match(settings.llm_model):
            raise ValueError("LLM_MODEL contains invalid characters")
        self.client, self.s = client, settings

    def _post(self, url: str, headers: dict[str, str], payload: dict, provider: str):
        return post_json(self.client, url, headers=headers, payload=payload, timeout=self.s.llm_timeout_seconds,
                         max_retries=self.s.llm_max_retries, provider=provider)

    def __repr__(self) -> str:  # never include settings/keys
        return f"{type(self).__name__}()"


class OpenAILLM(_Base):
    async def complete(self, system: str, user: str) -> str:
        base = (self.s.llm_base_url or "https://api.openai.com/v1").rstrip("/")
        data = await self._post(
            f"{base}/chat/completions",
            {"Authorization": f"Bearer {self.s.llm_api_key.get_secret_value()}"},
            {"model": self.s.llm_model, "temperature": self.s.llm_temperature, "max_tokens": self.s.llm_max_output_tokens,
             "response_format": {"type": "json_object"},
             "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
            "openai",
        )
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise UpstreamError("bad_response", provider="openai") from None


class GeminiLLM(_Base):
    BASE = "https://generativelanguage.googleapis.com/v1beta"

    async def complete(self, system: str, user: str) -> str:
        data = await self._post(
            f"{self.BASE}/models/{self.s.llm_model}:generateContent",
            {"x-goog-api-key": self.s.llm_api_key.get_secret_value()},
            {"systemInstruction": {"parts": [{"text": system}]},
             "contents": [{"role": "user", "parts": [{"text": user}]}],
             "generationConfig": {"temperature": self.s.llm_temperature, "maxOutputTokens": self.s.llm_max_output_tokens,
                                  "responseMimeType": "application/json"}},
            "gemini",
        )
        try:
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts if not p.get("thought"))
        except (KeyError, IndexError, TypeError):
            raise UpstreamError("bad_response", provider="gemini") from None


class AnthropicLLM(_Base):
    URL = "https://api.anthropic.com/v1/messages"

    async def complete(self, system: str, user: str) -> str:
        data = await self._post(
            self.URL,
            {"x-api-key": self.s.llm_api_key.get_secret_value(), "anthropic-version": "2023-06-01"},
            {"model": self.s.llm_model, "max_tokens": self.s.llm_max_output_tokens, "temperature": self.s.llm_temperature,
             "system": system, "messages": [{"role": "user", "content": user}]},
            "anthropic",
        )
        try:
            return "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
        except (KeyError, TypeError, AttributeError):
            raise UpstreamError("bad_response", provider="anthropic") from None


def build_llm(settings: Settings, client: httpx.AsyncClient) -> LLMClient:
    cls = {"openai": OpenAILLM, "gemini": GeminiLLM, "anthropic": AnthropicLLM}[settings.llm_provider]
    return cls(client, settings)
