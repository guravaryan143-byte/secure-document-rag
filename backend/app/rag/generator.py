"""Grounded answer generation.

The LLM is treated as an untrusted component: it only *proposes* an answer plus the numbers of
the excerpts it used. Everything that matters is then verified or rebuilt in code:
  * citations (document, page, chunk) are looked up from retrieval metadata by excerpt number,
    so the model can never invent a page number
  * 'unsupported' answers, missing citations, prompt leaks and unverified page mentions are
    handled deterministically
"""
from __future__ import annotations

import logging
import re
import secrets
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..utils.errors import UpstreamError
from ..utils.logging import log_event
from .llm import LLMClient
from .prompts import REFUSAL, build_system_prompt, build_user_prompt
from .validation import MAX_ANSWER_CHARS, ContextChunk, is_refusal, scrub_page_references

log = logging.getLogger("rag.generator")


class ModelOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")
    answer: str
    support: Literal["explicit", "inferred", "none"]
    used_sources: list[int] = Field(default_factory=list)


@dataclass
class GeneratedAnswer:
    answer: str
    grounding: Literal["explicit", "inferred", "none"]
    used: list[ContextChunk]
    reason: str | None = None  # why the answer is a refusal, if it is


def parse_model_output(raw: str) -> ModelOutput | None:
    text = raw.strip()
    candidates = [text]
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fenced:
        candidates.append(fenced.group(1))
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            return ModelOutput.model_validate_json(candidate)
        except ValueError:
            continue
    return None


def _refusal(reason: str) -> GeneratedAnswer:
    return GeneratedAnswer(REFUSAL, "none", [], reason)


class AnswerGenerator:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm
        self.canary = secrets.token_hex(8)  # planted in the system prompt; seeing it in output = prompt leak

    async def generate(self, question: str, context: list[ContextChunk]) -> GeneratedAnswer:
        nonce = secrets.token_hex(8)  # unguessable per request, so a document cannot forge the closing marker
        system = build_system_prompt(self.canary)
        user = build_user_prompt(question, [(c.number, c.text) for c in context], nonce)

        parsed, raw = None, ""
        for _attempt in range(2):  # one retry for a malformed (non-JSON) reply; then give up
            raw = await self.llm.complete(system, user)
            if self.canary in raw or nonce in raw:
                log_event(log, "prompt_leak_blocked", level=logging.WARNING)
                return _refusal("blocked")
            parsed = parse_model_output(raw)
            if parsed:
                break
        if parsed is None:
            raise UpstreamError("bad_response", provider="llm")

        answer = parsed.answer.strip()[:MAX_ANSWER_CHARS]
        if parsed.support == "none" or not answer or is_refusal(answer):
            return _refusal("unsupported")

        numbers = sorted({n for n in parsed.used_sources if 1 <= n <= len(context)})
        if not numbers:
            log_event(log, "answer_without_valid_citations", level=logging.WARNING)
            return _refusal("unverifiable")
        used = [context[n - 1] for n in numbers]

        answer, changed = scrub_page_references(answer, {c.chunk.page_number for c in used})
        if changed:
            log_event(log, "unverified_page_reference_removed", level=logging.WARNING)
        return GeneratedAnswer(answer, parsed.support, used)
