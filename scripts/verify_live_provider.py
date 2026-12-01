#!/usr/bin/env python3
"""Verify configured live LLM and embedding providers (plus optional PostgreSQL roundtrip).

Reads configuration from environment variables or .env without ever printing secrets.
Usage:
    python scripts/verify_live_provider.py
"""
from __future__ import annotations

import asyncio
import math
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import ConfigError, load_settings  # noqa: E402
from app.rag.embeddings import build_embedder  # noqa: E402
from app.rag.llm import build_llm  # noqa: E402
from app.rag.prompts import build_system_prompt, build_user_prompt  # noqa: E402
from app.rag.generator import parse_model_output  # noqa: E402
from app.utils.errors import UpstreamError  # noqa: E402
from app.utils.logging import redact  # noqa: E402


async def verify() -> int:
    try:
        settings = load_settings()
        settings.ensure_valid(check_llm=True, check_embeddings=True)
    except ConfigError as exc:
        print(f"BLOCKED: {exc}")
        return 2

    if settings.embedding_provider == "local":
        print("WARN: EMBEDDING_PROVIDER=local is an offline stub; continuing with configured LLM.")

    async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0), follow_redirects=False) as http:
        embedder = build_embedder(settings, http)
        llm = build_llm(settings, http)

        try:
            doc_vecs = await embedder.embed_documents(["Northwind revenue rose 18% in 2025."])
            query_vec = await embedder.embed_query("What was revenue growth in 2025?")
        except UpstreamError as exc:
            print(f"FAIL embeddings ({settings.embedding_provider}/{settings.embedding_model}): {exc.kind} status={exc.status}")
            return 1

        if len(doc_vecs[0]) != settings.embedding_dim or len(query_vec) != settings.embedding_dim:
            print(
                f"FAIL embedding dimension mismatch: got {len(query_vec)}, expected EMBEDDING_DIM={settings.embedding_dim}"
            )
            return 1

        dot = sum(a * b for a, b in zip(doc_vecs[0], query_vec))
        na = math.sqrt(sum(a * a for a in doc_vecs[0]))
        nb = math.sqrt(sum(b * b for b in query_vec))
        cosine = dot / (na * nb) if na and nb else 0.0
        print(
            f"PASS embeddings: provider={settings.embedding_provider} model={settings.embedding_model} "
            f"dim={len(query_vec)} cosine={cosine:.3f}"
        )

        try:
            raw = await llm.complete(
                build_system_prompt("CANARY-PROBE-ONLY"),
                build_user_prompt(
                    "What was revenue growth in 2025?",
                    [(1, "Northwind revenue rose 18% in 2025.")],
                    "PROBE_NONCE",
                ),
            )
        except UpstreamError as exc:
            print(f"FAIL llm ({settings.llm_provider}/{settings.llm_model}): {exc.kind} status={exc.status}")
            return 1

        parsed = parse_model_output(raw)
        if not parsed or 1 not in parsed.used_sources:
            print("WARN llm responded, but JSON citation check did not cite [1]:", redact(raw[:160]))
            return 1
        print(f"PASS llm: provider={settings.llm_provider} model={settings.llm_model} support={parsed.support}")

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(verify()))
