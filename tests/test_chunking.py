"""Chunk generation and metadata preservation."""
import uuid

from app.rag.loader import PageText, load_document
from app.rag.splitter import split_pages
from fakes import REPORT_PAGES, make_pdf


def _split(pages, size=500, overlap=100):
    return split_pages(pages, document_id="doc-1", user_id="user-1", filename="f.pdf", chunk_size=size, chunk_overlap=overlap)


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} talks about topic {i % 7} in some detail." for i in range(200))
    chunks = _split([PageText(1, text)])
    assert len(chunks) > 5
    assert all(len(c.text) <= 500 for c in chunks)
    assert all(chunks[i + 1].text[:20] in chunks[i].text for i in range(len(chunks) - 1))  # overlap carries context


def test_every_chunk_keeps_required_metadata():
    chunks = _split([PageText(3, "Alpha beta gamma delta. " * 80), PageText(7, "Epsilon zeta eta theta. " * 80)])
    pages = {c.page_number for c in chunks}
    assert pages == {3, 7}
    ids = [c.chunk_id for c in chunks]
    assert len(set(ids)) == len(ids)
    for c in chunks:
        uuid.UUID(c.chunk_id)
        meta = c.metadata()
        assert meta["document_id"] == "doc-1" and meta["user_id"] == "user-1" and meta["filename"] == "f.pdf"
        assert meta["page_number"] == c.page_number and meta["chunk_id"] == c.chunk_id
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_chunks_never_span_pages():
    chunks = _split([PageText(1, "PAGEONE marker text. " * 60), PageText(2, "PAGETWO marker text. " * 60)])
    for c in chunks:
        assert ("PAGEONE" in c.text) != ("PAGETWO" in c.text)
        assert c.page_number == (1 if "PAGEONE" in c.text else 2)


def test_tiny_fragments_are_dropped():
    assert _split([PageText(1, "12")]) == []


def test_plain_text_uses_page_zero():
    assert {c.page_number for c in _split([PageText(0, "Plain text content. " * 50)])} == {0}


def test_pdf_loader_returns_pages_in_order(tmp_path):
    path = tmp_path / "x.pdf"
    path.write_bytes(make_pdf(REPORT_PAGES))
    pages = load_document(path, "pdf", max_pages=50, max_chars=100_000)
    assert [p.page_number for p in pages] == [1, 2, 3]
    assert "revenue" in pages[0].text.lower() and "lisbon" in pages[1].text.lower()


def test_loader_strips_control_and_zero_width_characters(tmp_path):
    path = tmp_path / "x.txt"
    path.write_text("Hel\u200blo\x07 wor\u202eld, this is a long enough line of text.", encoding="utf-8")
    assert load_document(path, "text", max_pages=1, max_chars=1000)[0].text == "Hello world, this is a long enough line of text."


def test_metadata_is_stored_in_the_vector_database(ctx):
    h = ctx.register()
    doc = ctx.upload_report(h)
    rows = ctx.app.state.services.vectors.list_chunk_locations(
        ctx.client.get("/api/auth/me", headers=h).json()["id"], doc["id"])
    assert {page for page, _, _ in rows} == {1, 2, 3}
    assert all(uuid.UUID(chunk_id) for _, _, chunk_id in rows)
