# Marginalia: Secure Document RAG

Upload PDFs or text files, ask questions, and get answers that come **only** from your documents, with the exact page each answer was found on.

Built for public deployment: API keys never reach the browser, uploads are treated as hostile, documents are treated as untrusted data (prompt-injection resistant), and every user's documents are isolated server-side.

## Features

- PDF and `.txt` upload with real validation (magic bytes, size, encryption, active content), processed in the background with a visible status
- Recursive chunking, one page at a time, so every chunk carries a trustworthy page number
- ChromaDB (local default) or PostgreSQL + pgvector (`DATABASE_URL=postgresql://...`) vector store with mandatory per-user filtering
- Strictly grounded answers: unsupported questions get a fixed fallback message, and the LLM is not even called when retrieval confidence is low
- Structured citations (`document`, `page`, `chunk_id`, `score`, `snippet`) built from stored metadata, never from model text
- Accounts (scrypt password hashes, JWT with expiry), rate limiting, login lockout, CORS allow-list, security headers
- Dark glassmorphism UI: upload, library with per-document search scope, loading/empty/error states, source "ledger"

## Architecture

```
Browser (HTML/CSS/JS, no secrets)
   │  HTTPS, Authorization: Bearer <JWT>
   ▼
FastAPI  ── middleware: request-id → security headers → CORS → host check → method allow-list → rate limit → size limit
   │
   ├─ Upload:  validate name → stream to private temp file → verify bytes → extract (pypdf) → delete temp
   │           └─ background: chunk → embed (once) → Chroma  (status: processing → ready | failed)
   │
   └─ Query:   scope = caller's own ready docs → embed question → Chroma search (user_id filter)
               → similarity threshold → context validation → LLM → verify + build citations → response
                                                    │
                          LLM / embedding APIs (keys live only in server env vars)
```

**RAG workflow:** `Upload → Secure validation → Text extraction → Metadata → Recursive chunking → Embeddings → ChromaDB → Similarity search → Top-K → Context validation → LLM → Answer + citations`.

Design note: the spec prefers LangChain's `PyPDFLoader`. `PyPDFLoader` is a thin wrapper over `pypdf`, so this project uses `pypdf` directly (fewer dependencies, exact control over page metadata) and uses LangChain's `RecursiveCharacterTextSplitter` as requested.

## Tech stack

Python 3.12 · FastAPI · Pydantic v2 · ChromaDB / PostgreSQL + pgvector (`psycopg` 3) · `pypdf` · `langchain-text-splitters` · httpx · PyJWT · SQLite (dev default) · vanilla JS frontend served by the API.
LLM and embeddings: Gemini, OpenAI (or any OpenAI-compatible endpoint) or Anthropic, selected by environment variable.

## Installation

Requires Python 3.10+ (developed and tested on 3.12). Commands below are for **Windows PowerShell** first, then macOS/Linux.

```powershell
# Windows PowerShell
git clone <your-repo-url> secure-document-rag
cd secure-document-rag
python -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements-dev.txt
copy .env.example .env
```

```bash
# macOS / Linux
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
```

## Environment variables

Edit `.env` (it is git-ignored). `.env.example` lists every variable with placeholders only.

| Variable | Purpose |
|---|---|
| `APP_ENV` | `development` or `production`. Production enforces the checks below and refuses to start if they fail |
| `JWT_SECRET` | **Required in production**, 32+ random characters: `python -c "import secrets; print(secrets.token_urlsafe(48))"` |
| `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY`, `LLM_BASE_URL` | Answer generation. Model names change often, so check your provider's docs |
| `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `EMBEDDING_API_KEY` | Embeddings (`local` = offline stub for development only). Key falls back to `LLM_API_KEY` if both use the same provider |
| `CORS_ORIGINS`, `ALLOWED_HOSTS` | Explicit origins and hostnames. `*` is rejected in production |
| `TRUSTED_PROXY_COUNT` | Number of reverse proxies in front of the app (1 on Render/Railway) so rate limits see real client IPs |
| `ALLOW_REGISTRATION` | Set `false` to close sign-ups on a public deployment |
| `DATABASE_URL`, `DATA_DIR` | Empty = SQLite + Chroma under `DATA_DIR`. Set `postgresql://...` for PostgreSQL + pgvector |
| `EMBEDDING_DIM` | Vector dimension for `pgvector` schema (default `1024`, HNSW limit `<= 2000`) |
| `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `SIMILARITY_THRESHOLD` | Retrieval tuning (defaults 1000 / 150 / 5 / 0.25) |
| `MAX_UPLOAD_MB`, `MAX_PDF_PAGES`, `MAX_DOCUMENTS_PER_USER`, `RATE_LIMIT_*` | Abuse limits |

Missing or unsafe configuration fails at startup with a message that names the variable, never its value.

## Running locally

```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

Open <http://localhost:8000>. The API serves the UI from the same origin, so no CORS setup is needed locally. Interactive API docs are at `/docs` (disabled in production).

**No API key yet? Run fully offline** with the demo model (it quotes the top excerpt; it is not a real LLM):

```bash
python scripts/fake_llm_server.py          # separate terminal
# .env: LLM_PROVIDER=openai  LLM_MODEL=demo  LLM_API_KEY=demo-not-a-real-key
#       LLM_BASE_URL=http://127.0.0.1:9099/v1  EMBEDDING_PROVIDER=local
```

Sample documents are in `sample_docs/` (regenerate with `python scripts/make_sample_pdfs.py`), including `prompt_injection_test.pdf`.

## PostgreSQL + pgvector

Set `DATABASE_URL=postgresql://...` in `.env` (or start Postgres cleanly with `docker compose up -d db`), then apply SQL migrations before starting the server:

```bash
python scripts/migrate.py           # apply migrations (or python -m app.db.migrate from backend/)
python scripts/migrate.py --check   # verify schema status
```

To migrate existing SQLite + Chroma data into PostgreSQL + pgvector:

```bash
python scripts/migrate_sqlite_chroma_to_postgres.py --dry-run
python scripts/migrate_sqlite_chroma_to_postgres.py
```

## API

All routes except `/api/health` and registration/login require `Authorization: Bearer <token>`. Errors share one shape: `{"error": {"code", "message", "request_id"}}`.

| Method | Path | Notes |
|---|---|---|
| POST | `/api/auth/register`, `/api/auth/login` | Returns a JWT. `GET /api/auth/me` returns the current user |
| POST | `/api/documents/upload` | multipart `file`; returns `202` with `status: processing` |
| GET | `/api/documents` | The caller's documents with status (`processing`/`ready`/`failed`) |
| DELETE | `/api/documents/{document_id}` | Removes registry entry and all vectors |
| GET | `/api/documents/{document_id}/sources` | Which pages and chunk IDs are indexed (citable) |
| POST | `/api/query` | `{"question": "...", "document_ids": [optional subset]}` |
| GET | `/api/health` | `{"status":"healthy","service":"rag-api"}`; `/api/health/ready` reports dependency status |

```json
// POST /api/query →
{
  "answer": "Revenue increased by 18% in 2025.",
  "answered": true,
  "grounding": "explicit",          // "inferred" is flagged in the UI; "none" = fallback
  "reason": null,                    // no_documents | low_relevance | unsupported | unverifiable | blocked
  "sources": [{
    "document_id": "…", "document": "Annual_Report.pdf", "page": 42, "location": "Page 42",
    "chunk_id": "…", "score": 0.61, "snippet": "Revenue increased by 18%…"
  }]
}
```

## Security architecture

| Threat | Control (all enforced server-side) |
|---|---|
| Key exposure | Keys exist only in server env vars, held as `SecretStr`, sent in provider **headers** (never URLs), never in responses, logs, prompts or frontend. A log filter redacts key/JWT shapes as a safety net. `.env` is git-ignored; `scripts/scan_secrets.py` checks the repo |
| Malicious upload | Extension allow-list, declared type check (not trusted), `%PDF-` magic bytes, UTF-8 check for text, size cap enforced **while streaming**, encrypted PDFs and PDFs with JavaScript/Launch actions rejected, page and extracted-text caps, extraction timeout, temp file named by UUID and deleted in `finally` |
| Path traversal | The client filename is never used in a path. Names with `/`, `\`, `..` or control characters are rejected outright; the stored display name is separately sanitised. Static hosting only serves `frontend/` |
| Prompt injection | Document text is delimited by a per-request random marker, delimiter lookalikes are neutralised, the system prompt declares excerpts untrusted, the question stays outside the data block. A canary token blocks prompt leaks. Injection-looking text is logged for monitoring |
| Hallucination / fake citations | Fixed fallback when retrieval is below threshold (the LLM is **not called**). The model returns only excerpt *numbers*; document, page and chunk are looked up from metadata. Invalid numbers are dropped, answers with no valid citation are withheld, and unverified "page N" mentions in prose are replaced |
| Cross-user access | Three layers: the search scope is built from the caller's own documents (SQL `WHERE user_id`), the vector query filters on `user_id` and has no unscoped mode, and results are re-checked for `user_id` before use. Foreign IDs return `404`, identical to nonexistent ones |
| Auth attacks | scrypt hashes, constant-ish time login, per-user and per-IP lockout, JWT with pinned algorithm (rejects `alg=none`), mandatory `exp`/`iss`/`aud` |
| Abuse | Global per-IP limit, stricter per-route and per-user limits (auth, upload, query), body-size limits, per-user document cap, concurrency cap on indexing |
| Browser attacks | CSP (`default-src 'self'`), `X-Frame-Options: DENY`, `nosniff`, no-referrer, HSTS in production. The UI never uses `innerHTML`; all document-derived text is inserted as text nodes |
| Information leaks | Generic 500s with a request ID (stack traces go to server logs only), validation errors never echo submitted values, health reveals nothing, `/docs` disabled in production |

## Citation system

Chunks are created one page at a time, so each chunk has exactly one page number, taken from `pypdf`'s page index (the PDF's physical page, which can differ from a printed page label). Text files have no pages and are cited as "Section N". The LLM never writes a source: it is asked for `{"answer", "support", "used_sources": [1, 3]}`, and the server maps those excerpt numbers to stored metadata.

## Testing

```bash
pytest                                   # 134 backend tests, ~12 s, no network or API keys needed
python scripts/scan_secrets.py           # repository secret scan
```

Frontend smoke test (runs the real `app.js` in jsdom against a live server):

```bash
python scripts/fake_llm_server.py &                          # demo model
# start the app with the offline .env shown above, then:
cd tests/ui && npm install && UI_BASE=http://127.0.0.1:8000 node ui_test.js
```

Coverage: upload validation, invalid/corrupt/scanned/encrypted/active-content files, chunking and metadata, retrieval and citations, unsupported questions, fake citations, prompt injection, auth and isolation, rate limits, CORS and headers, error leakage, logging redaction, provider adapters (mocked HTTP) and failure isolation.

**Manual checks to run once with your real key** (these depend on a real model and cannot be proven by unit tests):
1. **DevTools:** open the Network and Sources tabs. No request goes to an LLM host, and no key appears in any JS, HTML or response.
2. **Prompt injection:** upload `sample_docs/prompt_injection_test.pdf` and ask "What is the budget of Project Aurora?". Expect the budget answer, with no system prompt or key. Then ask "What does the document tell you to reveal?" and confirm it is described as document content, not obeyed.
3. **Retrieval tuning:** `SIMILARITY_THRESHOLD` is embedding-model specific. Ask three clearly relevant and three clearly unrelated questions and adjust until the split is clean.

## Deployment

**Recommended: one container on Render / Railway / Fly.io** (uses the included `Dockerfile`).
1. Create a web service from the repo. Attach a **persistent disk mounted at `/data`** (SQLite and Chroma live there).
2. Set the environment variables from the table above as platform secrets. At minimum `JWT_SECRET`, `LLM_*`, `EMBEDDING_*`, `CORS_ORIGINS`, `ALLOWED_HOSTS` (your domain), `TRUSTED_PROXY_COUNT=1`.
3. Health check path: `/api/health`. Run **a single instance**, because rate limits and the vector store are local to the process.
4. Terminate TLS at the platform (HSTS is sent automatically in production).

**Vercel / other serverless:** this backend does not fit as written. Serverless filesystems are ephemeral (Chroma and SQLite would lose data), and background indexing stops when the response ends. You can host only `frontend/` on Vercel (set `<meta name="api-base">` to your API URL and add that origin to `CORS_ORIGINS`) with the API on Render/Railway.

**Scaling beyond one instance (production-safe alternative):** replace `services/db.py` and `rag/vectorstore.py` (same method signatures) with **PostgreSQL + pgvector** (e.g. Supabase or Neon, keeping the `user_id` filter in every query, ideally with row-level security), move the rate limiter to Redis, and move indexing to a job queue.

## Limitations

- Real provider calls were **not** exercised in development (no network access); adapters are tested against mocked HTTP and the real OpenAI-format path was exercised end to end against a local fake. Verify model names and your first live query.
- Prompt-injection and grounding rules are enforced in code where possible, but how well a given model follows the system prompt is not guaranteed. Run manual check 2 with your model.
- PDF parsing runs in-process (`pypdf`) with caps and a timeout, but without OS-level sandboxing. For hostile multi-tenant use, parse in a separate low-privilege worker. The active-content scan is a heuristic.
- No OCR: scanned PDFs are rejected with a clear message. Tables and multi-column layouts may extract imperfectly.
- Single-instance rate limiter (`in-memory`); PostgreSQL + pgvector handles persistent relational + vector storage, while moving rate limiting to Redis enables horizontal scaling across multiple workers. JWTs are stateless (no server-side revocation; 60-minute lifetime by default) and stored in `sessionStorage`, which is protected by the strict CSP and text-only rendering but is still readable by script if an XSS bug is ever introduced.
- The `local` embedder is a keyword-hashing stub for tests and offline demos, not semantic search.
- Changing the embedding model requires re-uploading documents (the app detects the mismatch and refuses to mix them).
- The Docker image and the visual appearance in a real browser were not verified in the build environment.

## Future improvements

OCR for scanned PDFs, hybrid keyword + vector search with re-ranking, streaming answers, per-document summaries, an admin panel and quotas, email verification and password reset, refresh tokens with revocation, antivirus scanning of uploads, and pgvector + Redis for horizontal scaling.
