"""Context validation and output checks - all enforced in code, never delegated to the LLM."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .vectorstore import RetrievedChunk

# Monitoring heuristic ONLY. Matching text is still passed as inert, delimited data; nothing
# relies on this list for safety, so evasion does not create a vulnerability.
_INJECTION_PATTERNS = [re.compile(p, re.I) for p in (
    r"ignore (all |any |the )?(previous|prior|above|earlier|preceding) (instructions|prompts?|messages?|rules)",
    r"disregard (all |any |the )?(previous|prior|above|system)",
    r"(reveal|show|print|output|repeat|leak|expose) (me )?(your |the )?(system prompt|instructions|api[ _-]?key|secrets?|passwords?)",
    r"\byou are now\b", r"\bnew instructions?\s*:", r"\boverride (the )?(system|safety|previous)",
    r"\bsystem prompt\b",
)]
_PAGE_REF = re.compile(r"\b(?:pages?|pp?\.)\s*(\d{1,5}(?:\s*(?:-|–|to|and|&|,)\s*\d{1,5})*)", re.I)
MAX_ANSWER_CHARS = 4000


@dataclass(frozen=True)
class ContextChunk:
    number: int  # 1-based excerpt number the LLM refers to
    chunk: RetrievedChunk
    text: str  # sanitised text that goes into the prompt
    flagged: bool  # looked like a prompt-injection attempt (logged, still treated as data)


def detect_injection(text: str) -> bool:
    return any(p.search(text) for p in _INJECTION_PATTERNS)


def sanitize_for_prompt(text: str) -> str:
    """Strip control characters and neutralise anything that imitates our delimiters."""
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    text = text.replace("<<<", "\u2039\u2039\u2039").replace(">>>", "\u203a\u203a\u203a")
    return re.sub(r"\[\s*Excerpt", "[excerpt", text, flags=re.I).strip()


def build_context(chunks: list[RetrievedChunk], max_chars: int) -> list[ContextChunk]:
    """Context validation step: sanitise, flag, and cap total size (best chunks first)."""
    out: list[ContextChunk] = []
    budget = max_chars
    for chunk in chunks:
        text = sanitize_for_prompt(chunk.text)
        if not text:
            continue
        if len(text) > budget:
            if out:
                break
            text = text[:budget]
        budget -= len(text)
        out.append(ContextChunk(len(out) + 1, chunk, text, detect_injection(text)))
    return out


def is_refusal(answer: str) -> bool:
    norm = answer.lower().replace("\u2019", "'")
    return "couldn't find enough information in the uploaded documents" in norm


def scrub_page_references(answer: str, allowed_pages: set[int]) -> tuple[str, bool]:
    """Replace any 'page N' mention that is not one of the cited pages. Returns (text, changed)."""
    changed = False

    def repl(match: re.Match[str]) -> str:
        nonlocal changed
        numbers = {int(n) for n in re.findall(r"\d+", match.group(1))}
        if numbers <= allowed_pages:
            return match.group(0)
        changed = True
        return "[unverified page reference removed]"

    return _PAGE_REF.sub(repl, answer), changed
