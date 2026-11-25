"""Retrieval, citations built from metadata, unsupported questions, hallucination controls."""
import asyncio
import re
import uuid

from app.rag.prompts import REFUSAL
from fakes import FakeLLM, make_pdf


def _ask(ctx, h, q, **kw):
    r = ctx.ask(h, q, **kw)
    assert r.status_code == 200, r.text
    return r.json()


def test_retriever_preserves_metadata(ctx):
    h = ctx.register()
    doc = ctx.upload_report(h)
    services = ctx.app.state.services
    uid = ctx.client.get("/api/auth/me", headers=h).json()["id"]
    result = asyncio.run(services.retriever.retrieve("revenue growth 2025", user_id=uid, document_ids=[doc["id"]], top_k=5, threshold=0.2))
    top = result.chunks[0]
    assert top.page_number == 1 and top.filename == "report.pdf" and top.document_id == doc["id"] and top.user_id == uid
    uuid.UUID(top.chunk_id)
    assert "revenue" in top.text.lower() and top.score >= 0.2


def test_answer_cites_the_page_the_text_came_from(ctx):
    h = ctx.register()
    doc = ctx.upload_report(h)
    ctx.llm.reply("Revenue increased by 18% in 2025.")
    body = _ask(ctx, h, "What was the revenue growth in 2025?")
    assert body["answered"] and body["grounding"] == "explicit"
    src = body["sources"][0]
    assert (src["document"], src["page"], src["location"], src["document_id"]) == ("report.pdf", 1, "Page 1", doc["id"])
    uuid.UUID(src["chunk_id"])
    assert "revenue" in src["snippet"].lower()

    ctx.llm.reply("The new office is in Lisbon.")
    assert _ask(ctx, h, "Where did the engineering team open a new office?")["sources"][0]["page"] == 2


def test_citations_come_from_metadata_not_from_the_model(ctx):
    """Test 5: the model cannot invent page numbers - neither in structured sources nor in prose."""
    h = ctx.register()
    ctx.upload_report(h)
    ctx.llm.reply("Revenue grew 18% (see page 99 and also p. 42).", used=[1, 99, -3])
    body = _ask(ctx, h, "What was the revenue growth in 2025?")
    assert [s["page"] for s in body["sources"]] == [1]  # 99 and -3 are not valid excerpt numbers
    assert "99" not in body["answer"] and "42" not in body["answer"]
    assert body["answer"].count("[unverified page reference removed]") == 2


def test_verified_page_mentions_are_kept(ctx):
    h = ctx.register()
    ctx.upload_report(h)
    ctx.llm.reply("As stated on page 1, revenue rose 18%.")
    assert "page 1" in _ask(ctx, h, "What was the revenue growth in 2025?")["answer"]


def test_answer_without_valid_citation_is_withheld(ctx):
    h = ctx.register()
    ctx.upload_report(h)
    for used in ([], [7]):
        ctx.llm.reply("Revenue rose 18%.", used=used)
        body = _ask(ctx, h, "What was the revenue growth in 2025?")
        assert not body["answered"] and body["reason"] == "unverifiable" and body["sources"] == []


def test_unsupported_question_never_reaches_the_llm(ctx):
    """Test 4: unrelated question -> fallback message, no model call, no sources."""
    h = ctx.register()
    ctx.upload_report(h)
    body = _ask(ctx, h, "What is the capital of France?")
    assert body["answer"] == REFUSAL and body["answered"] is False and body["reason"] == "low_relevance"
    assert body["sources"] == [] and ctx.llm.calls == []


def test_model_declaring_no_support_yields_the_fallback(ctx):
    h = ctx.register()
    ctx.upload_report(h)
    ctx.llm.reply("The CEO is Jane Doe.", support="none", used=[1])
    body = _ask(ctx, h, "What was the revenue growth in 2025?")
    assert body["answer"] == REFUSAL and body["reason"] == "unsupported" and body["sources"] == []


def test_inferred_answers_are_labelled(ctx):
    h = ctx.register()
    ctx.upload_report(h)
    ctx.llm.reply("Inference: growth was subscription driven.", support="inferred")
    assert _ask(ctx, h, "What was the revenue growth in 2025?")["grounding"] == "inferred"


def test_no_documents_means_no_llm_call(ctx):
    h = ctx.register()
    body = _ask(ctx, h, "Anything at all?")
    assert body["reason"] == "no_documents" and ctx.llm.calls == []


def test_similarity_threshold_is_configurable(make_ctx):
    ctx = make_ctx(similarity_threshold=0.99)
    h = ctx.register()
    ctx.upload_report(h)
    body = _ask(ctx, h, "What was the revenue growth in 2025?")
    assert body["reason"] == "low_relevance" and ctx.llm.calls == []


def test_top_k_limits_context(make_ctx):
    ctx = make_ctx(top_k=2, chunk_size=200, chunk_overlap=20)
    h = ctx.register()
    text = "\n\n".join(f"Paragraph {i}: the quarterly revenue figure for region {i} was reported as strong." for i in range(8))
    assert ctx.upload(h, text.encode(), "regions.txt", "text/plain").status_code == 202
    ctx.llm.reply("Strong.")
    _ask(ctx, h, "What was the quarterly revenue?")
    assert len(re.findall(r"\[Excerpt \d+\]", ctx.llm.calls[0][1])) <= 2


def test_text_documents_cite_sections_not_fake_pages(ctx):
    h = ctx.register()
    ctx.upload(h, b"The launch review is scheduled for Thursday afternoon.", "notes.txt", "text/plain")
    body = _ask(ctx, h, "When is the launch review?")
    assert body["sources"][0]["page"] is None and body["sources"][0]["location"] == "Section 1"


def test_query_can_be_scoped_to_selected_documents(ctx):
    h = ctx.register()
    a = ctx.upload_report(h, filename="a.pdf")
    b = ctx.upload_report(h, filename="b.pdf")
    body = _ask(ctx, h, "What was the revenue growth in 2025?", document_ids=[b["id"]])
    assert {s["document_id"] for s in body["sources"]} == {b["id"]} and body["sources"][0]["document"] == "b.pdf"


def test_sources_endpoint_lists_citable_pages(ctx):
    h = ctx.register()
    doc = ctx.upload_report(h)
    body = ctx.client.get(f"/api/documents/{doc['id']}/sources", headers=h).json()
    assert [p["page"] for p in body["pages"]] == [1, 2, 3] and body["filename"] == "report.pdf"
    assert all(p["chunk_ids"] for p in body["pages"])


def test_embeddings_are_generated_once_not_per_query(make_ctx):
    from app.rag.embeddings import HashEmbedder

    class Counting(HashEmbedder):
        docs = queries = 0

        async def embed_documents(self, texts):
            Counting.docs += 1
            return await super().embed_documents(texts)

        async def embed_query(self, text):
            Counting.queries += 1
            return await super().embed_query(text)

    ctx = make_ctx(embedder=Counting())
    h = ctx.register()
    ctx.upload_report(h)
    for _ in range(3):
        _ask(ctx, h, "What was the revenue growth in 2025?")
    assert (Counting.docs, Counting.queries) == (1, 3)


def test_delete_removes_vectors_and_registry_entry(ctx):
    h = ctx.register()
    doc = ctx.upload_report(h)
    uid = ctx.client.get("/api/auth/me", headers=h).json()["id"]
    vectors = ctx.app.state.services.vectors
    assert vectors.list_chunk_locations(uid, doc["id"])
    r = ctx.client.delete(f"/api/documents/{doc['id']}", headers=h)
    assert r.status_code == 200 and r.json() == {"deleted": True, "document_id": doc["id"]}
    assert vectors.list_chunk_locations(uid, doc["id"]) == []
    assert ctx.client.get("/api/documents", headers=h).json()["documents"] == []
    assert _ask(ctx, h, "revenue?")["reason"] == "no_documents"
