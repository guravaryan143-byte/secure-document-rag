"""Upload hardening: type/size/content validation, path traversal, cleanup."""
import io
import uuid

import pypdf
import pytest

from app.utils.errors import AppError
from app.utils.files import validate_filename
from fakes import REPORT_PAGES, make_pdf


def _code(resp):
    return resp.json()["error"]["code"]


def test_valid_pdf_is_accepted_and_indexed(ctx):
    h = ctx.register()
    doc = ctx.upload_report(h)
    assert doc["status"] == "processing" and doc["pages"] == 3 and doc["filename"] == "report.pdf"
    uuid.UUID(doc["id"])  # server-generated UUID
    listed = ctx.client.get("/api/documents", headers=h).json()["documents"][0]
    assert listed["status"] == "ready" and listed["chunks"] >= 3


def test_text_file_is_accepted(ctx):
    h = ctx.register()
    r = ctx.upload(h, b"Meeting notes: the launch review is on Thursday.", "notes.txt", "text/plain")
    assert r.status_code == 202 and r.json()["file_type"] == "text" and r.json()["pages"] is None


@pytest.mark.parametrize("name,content,ctype,status,code", [
    ("malware.exe", b"MZ\x90\x00", "application/octet-stream", 415, "UNSUPPORTED_FILE_TYPE"),
    ("page.html", b"<script>alert(1)</script>", "text/html", 415, "UNSUPPORTED_FILE_TYPE"),
    ("archive.pdf.exe", b"%PDF-1.4", "application/pdf", 415, "UNSUPPORTED_FILE_TYPE"),
    ("fake.pdf", b"this is not a pdf at all", "application/pdf", 422, "INVALID_FILE"),
    ("empty.pdf", b"", "application/pdf", 422, "EMPTY_FILE"),
    ("binary.txt", b"abc\x00def", "text/plain", 422, "INVALID_FILE"),
    ("latin1.txt", "caf\xe9 cr\xe8me".encode("latin-1"), "text/plain", 422, "INVALID_FILE"),
])
def test_invalid_files_are_rejected(ctx, name, content, ctype, status, code):
    h = ctx.register()
    r = ctx.upload(h, content, name, ctype)
    assert r.status_code == status and _code(r) == code
    assert ctx.client.get("/api/documents", headers=h).json()["documents"] == []


def test_content_type_header_is_not_trusted(ctx, report_pdf):
    h = ctx.register()
    assert ctx.upload(h, report_pdf, "report.pdf", "image/png").status_code == 415  # wrong declared type
    # A correct header does not rescue wrong bytes either:
    assert ctx.upload(h, b"MZ not a pdf", "report.pdf", "application/pdf").status_code == 422


def test_corrupted_pdf_rejected(ctx):
    h = ctx.register()
    r = ctx.upload(h, b"%PDF-1.4\n" + bytes(range(256)) * 4, "broken.pdf")
    assert r.status_code == 422 and _code(r) in {"INVALID_PDF", "EMPTY_PDF", "NO_EXTRACTABLE_TEXT"}


def test_scanned_pdf_without_text_rejected(ctx):
    h = ctx.register()
    r = ctx.upload(h, make_pdf(["", ""]), "scan.pdf")
    assert r.status_code == 422 and _code(r) == "NO_EXTRACTABLE_TEXT"
    assert "OCR" in r.json()["error"]["message"]


def test_encrypted_pdf_rejected(ctx):
    writer = pypdf.PdfWriter()
    writer.append(pypdf.PdfReader(io.BytesIO(make_pdf(["confidential text for encryption test"]))))
    try:
        writer.encrypt("pw", algorithm="AES-256")
    except Exception:
        pytest.skip("AES encryption backend (cryptography) not installed")
    buf = io.BytesIO()
    writer.write(buf)
    h = ctx.register()
    r = ctx.upload(h, buf.getvalue(), "locked.pdf")
    assert r.status_code == 422 and _code(r) == "ENCRYPTED_PDF"


def test_pdf_with_javascript_rejected(ctx):
    writer = pypdf.PdfWriter()
    writer.append(pypdf.PdfReader(io.BytesIO(make_pdf(["harmless looking page with enough text"]))))
    from pypdf.generic import DictionaryObject, NameObject, TextStringObject
    writer._root_object[NameObject("/OpenAction")] = DictionaryObject(
        {NameObject("/S"): NameObject("/JavaScript"), NameObject("/JS"): TextStringObject("app.alert('hi');")})
    buf = io.BytesIO()
    writer.write(buf)
    r = ctx.upload(ctx.register(), buf.getvalue(), "active.pdf")
    assert r.status_code == 422 and _code(r) == "SUSPICIOUS_FILE"


def test_path_traversal_filename_rejected_over_http(ctx, tmp_path):
    h = ctx.register()
    r = ctx.upload(h, b"top secret", "../../secret.txt", "text/plain")
    assert r.status_code == 400 and _code(r) == "INVALID_FILENAME"
    assert list(tmp_path.rglob("secret.txt")) == []  # nothing was written anywhere


@pytest.mark.parametrize("bad", ["../../secret.txt", "..\\..\\secret.txt", "/etc/passwd.txt", "a/b.txt", "c:\\x\\y.pdf",
                                 "name\x00.pdf", "bad\x1fname.txt", "..", "", "   ", None, "x" * 300 + ".pdf"])
def test_validate_filename_rejects_dangerous_names(bad):
    with pytest.raises(AppError) as exc:
        validate_filename(bad)
    assert exc.value.status_code in (400, 415)


def test_filename_is_sanitised_and_never_used_as_a_path(ctx):
    h = ctx.register()
    r = ctx.upload(h, b"Some harmless text content for the file.", "report<1>&x.txt", "text/plain")
    assert r.status_code == 202
    assert r.json()["filename"] == "report1x.txt"
    assert validate_filename("My Report (final).PDF") == ("pdf", "My Report (final).pdf")


def test_oversize_file_rejected_by_app_check(ctx):
    h = ctx.register()  # limit is 1 MB in tests; 1.05 MB passes the transport allowance but not the app limit
    r = ctx.upload(h, b"%PDF-1.4\n" + b"0" * 1_070_000, "big.pdf")
    assert r.status_code == 413 and _code(r) == "FILE_TOO_LARGE"


def test_oversize_request_rejected_by_content_length(ctx):
    h = ctx.register()
    r = ctx.upload(h, b"%PDF-1.4\n" + b"0" * 3_000_000, "huge.pdf")
    assert r.status_code == 413 and _code(r) == "REQUEST_TOO_LARGE"


def test_oversize_streamed_body_rejected_without_content_length(ctx):
    h = ctx.register()

    def chunks():
        for _ in range(40):
            yield b"x" * 100_000  # 4 MB, no Content-Length (chunked)

    r = ctx.client.post("/api/documents/upload", headers={**h, "content-type": "multipart/form-data; boundary=zz"}, content=chunks())
    assert r.status_code == 413


def test_upload_requires_authentication(ctx, report_pdf):
    assert ctx.upload({}, report_pdf).status_code == 401


def test_missing_file_field_is_a_validation_error(ctx):
    r = ctx.client.post("/api/documents/upload", headers=ctx.register(), data={"nope": "x"})
    assert r.status_code == 422 and _code(r) == "VALIDATION_ERROR"


def test_temp_files_are_cleaned_up(ctx, report_pdf):
    h = ctx.register()
    ctx.upload(h, report_pdf)
    ctx.upload(h, b"not a pdf", "bad.pdf")
    ctx.upload(h, make_pdf([""]), "scan.pdf")
    tmp = ctx.settings.tmp_upload_path
    assert tmp.exists() and list(tmp.iterdir()) == []


def test_upload_directory_is_not_publicly_served(ctx):
    assert not str(ctx.settings.tmp_upload_path).startswith(str(ctx.settings.frontend_path))


def test_per_user_document_limit(make_ctx, report_pdf):
    ctx = make_ctx(max_documents_per_user=2)
    h = ctx.register()
    assert ctx.upload(h, report_pdf, "a.pdf").status_code == 202
    assert ctx.upload(h, report_pdf, "b.pdf").status_code == 202
    r = ctx.upload(h, report_pdf, "c.pdf")
    assert r.status_code == 409 and _code(r) == "DOCUMENT_LIMIT"
