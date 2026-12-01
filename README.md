# Marginalia — Secure Document RAG

Marginalia is a security-hardened document question-answering platform (PDF and UTF-8 `.txt`). Users create accounts, upload documents into isolated per-tenant storage, and ask questions whose answers come strictly from retrieved passages with server-verified page citations.

---

## 1. Project Overview

Marginalia treats uploaded files, retrieved text, and LLM output as untrusted inputs:
- API keys remain strictly server-side (`SecretStr`) and are never shipped to the browser or returned in errors/logs.
- Every relational query, vector search, and post-retrieval filter enforces caller identity (`user_id` from the verified JWT).
- Citations (`document`, `page`, `location`, `chunk_id`, `score`, `snippet`) are reconstructed server-side from stored metadata, preventing fabricated page numbers.

## 2. Features

- **Document validation & extraction:** Extension/MIME checks, `%PDF-` magic-byte and UTF-8 checks, size limits enforced while streaming, encrypted PDF rejection, heuristic rejection of PDF active content (`/JavaScript`, `/Launch`, `/XFA`), page/character caps, extraction timeouts, and UUID temp files cleaned in `finally`.
- **Page-accurate chunking:** Per-page `RecursiveCharacterTextSplitter` guarantees every chunk maps to a physical 1-based PDF page (or `"Section N"` for plain text).
- **Dual storage backends:**
  - **Production:** PostgreSQL + `pgvector` (`psycopg` 3 connection pool, HNSW cosine index, `ON DELETE CASCADE`, versioned SQL migrations).
  - **Development / testing default:** Local SQLite + ChromaDB (`DATA_DIR`).
- **Multi-provider AI support:** Switchable Google Gemini, OpenAI (or OpenAI-compatible HTTPS endpoints), and Anthropic Claude via environment variables.
- **Strictly grounded RAG:** Queries below `SIMILARITY_THRESHOLD` short-circuit with a refusal without invoking the LLM; unverified page mentions or unsupported claims are withheld or scrubbed.
- **Security hardening:** `scrypt` password hashing, per-user/IP login lockout, pinned `HS256` JWTs (`iss`, `aud`, `exp`), sliding-window rate limits, CSP (`default-src 'self'`), security headers, host allow-list, and log redaction for keys, JWTs, and PostgreSQL DSN passwords.
- **Vanilla JS interface:** Responsive dark glassmorphism UI using `sessionStorage`-only JWT persistence, upload progress, live document indexing status, per-document search scope, skeleton loading states, and expandable source cards built without `innerHTML`.

## 3. System Architecture

1. **Same-origin delivery:** FastAPI mounts `frontend/` at `/` and serves API routes under `/api/*`.
2. **Storage wiring:** `backend/app/services/container.py` selects `PostgresDatabase` + `PostgresVectorIndex` when `DATABASE_URL` starts with `postgresql://` or `postgres://`, and SQLite `Database` + Chroma `VectorStore` otherwise.
3. **Ingestion flow:** Upload requests stream to private temp storage, validate structure, extract page text synchronously, create a `processing` record, and dispatch background chunking, one-time embedding, and vector insertion.
4. **Query flow:** Owned ready document IDs form the explicit scope -> embed query -> tenant-filtered cosine similarity search -> threshold + context validation -> delimited untrusted prompt with random nonce + canary -> JSON output parse & citation lookup -> response.

## 4. Technology Stack

- **Backend:** Python 3.12 / 3.13, FastAPI, Pydantic v2, `pydantic-settings`, Uvicorn, `httpx`, PyJWT
- **Document & RAG:** `pypdf`, `langchain-text-splitters`
- **Database & Vector Search:** PostgreSQL 16 + `pgvector` (`psycopg[binary,pool]`, `pgvector`), SQLite + ChromaDB (local fallback)
- **Frontend:** Vanilla HTML, CSS, JavaScript (served same-origin; tested via `jsdom`)
- **Containerization:** Docker (`python:3.12-slim`) & Docker Compose (`pgvector/pgvector:pg16`)

## 5. Architecture Diagram

```mermaid
flowchart LR
    U["Browser UI (HTML / CSS / Vanilla JS)"] -->|"HTTPS + Bearer JWT"| M["FastAPI Middleware (Request ID, Security Headers, CORS, TrustedHost, Rate & Body Limits)"]
    M --> Auth["Auth Router (/api/auth/*)"]
    M --> Docs["Documents Router (/api/documents/*)"]
    M --> Query["Query Router (/api/query)"]

    Auth --> Repo["DocumentRepository (PostgresDatabase / SQLite)"]
    Docs -->|"Validate & Stream"| Extractor["pypdf / UTF-8 Loader + Page Splitter"]
    Extractor -->|"Embed Once"| Emb["Embedder (Gemini / OpenAI / Local)"]
    Emb --> Vec["VectorIndex (pgvector HNSW / ChromaDB)"]
    Docs --> Repo

    Query -->|"1. Owned Ready Scope"| Repo
    Query -->|"2. Query Vector"| Emb
    Query -->|"3. Tenant-Filtered Top-K"| Vec
    Query -->|"4. Delimited Excerpts + Nonce + Canary"| LLM["LLMClient (Gemini / OpenAI / Anthropic)"]
    LLM -->|"5. Server-Verified Citations"| U
```

## 6. Installation Instructions

Requires Python 3.10+ (Docker image uses Python 3.12; local suite verified on Python 3.13) and Node.js 20+ for the UI smoke test.

**Windows PowerShell:**
```powershell
git clone <your-repo-url> secure-document-rag
cd secure-document-rag
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
copy .env.example .env
```

**macOS / Linux:**
```bash
git clone <your-repo-url> secure-document-rag
cd secure-document-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
```

## 7. Local Development Setup

### Option A: Offline Demo Mode (SQLite + ChromaDB + Fake LLM)

Run fully offline without external API keys (the demo server echoes the top excerpt; it is not a real model):

```bash
# Terminal 1
python scripts/fake_llm_server.py
```

Configure `.env`:
```dotenv
APP_ENV=development
LLM_PROVIDER=openai
LLM_MODEL=demo
LLM_API_KEY=demo-not-a-real-key
LLM_BASE_URL=http://127.0.0.1:9099/v1
EMBEDDING_PROVIDER=local
```

```bash
# Terminal 2
cd backend
uvicorn app.main:app --reload --port 8000
```

Open <http://localhost:8000>. Interactive Swagger docs are at `/docs` (disabled in `production`).

### Option B: Local with Real Providers & PostgreSQL

Start PostgreSQL + `pgvector` using Docker Compose (`docker compose up -d db --wait`), set `DATABASE_URL` and provider keys in `.env`, run `python scripts/migrate.py`, and start `uvicorn app.main:app --reload --port 8000` from `backend/`.

Sample files live in `sample_docs/` (regenerate via `python scripts/make_sample_pdfs.py`), including `prompt_injection_test.pdf`.

## 8. Environment Configuration

Copy `.env.example` to `.env` (git-ignored). Every variable in `.env.example` contains placeholders only.

| Variable | Purpose |
|---|---|
| `APP_ENV` | `development`, `test`, or `production`. `production` requires strong `JWT_SECRET`, explicit `CORS_ORIGINS` / `ALLOWED_HOSTS`, and non-local embeddings |
| `JWT_SECRET`, `JWT_EXPIRE_MINUTES` | Required >= 32 chars in production (`python -c "import secrets; print(secrets.token_urlsafe(48))"`) |
| `ALLOWED_HOSTS`, `CORS_ORIGINS`, `TRUSTED_PROXY_COUNT` | Allowed HTTP `Host` headers, CORS allow-list (no `*` in prod), proxy hop count (`1` on Render/nginx) |
| `ALLOW_REGISTRATION` | `true` or `false` to disable public sign-ups |
| `DATABASE_URL`, `DATA_DIR` | Empty = SQLite + Chroma under `DATA_DIR`. Set `postgresql://...` (or `postgres://...`) for PostgreSQL + `pgvector` |
| `DB_POOL_MIN`, `DB_POOL_MAX`, `DB_CONNECT_TIMEOUT` | `psycopg_pool` pool sizing and checkout timeout (seconds) |
| `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY`, `LLM_BASE_URL` | `gemini`, `openai`, or `anthropic` (`LLM_BASE_URL` uses `https://` for remote hosts) |
| `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `EMBEDDING_API_KEY`, `EMBEDDING_DIM` | `gemini`, `openai`, or `local` (dev only); `EMBEDDING_DIM` must match schema (`<= 2000` for pgvector HNSW) |
| `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `SIMILARITY_THRESHOLD` | Retrieval tuning (defaults `1000` / `150` / `5` / `0.25`) |
| `MAX_UPLOAD_MB`, `MAX_PDF_PAGES`, `MAX_DOCUMENTS_PER_USER`, `RATE_LIMIT_*` | Abuse & upload quotas |

## 9. PostgreSQL Setup

1. Provision a PostgreSQL 15/16+ database with the `pgvector` extension enabled (e.g., Render PostgreSQL, Supabase, Neon, RDS, or local `docker compose up -d db`).
2. For managed cloud Postgres, require TLS in `DATABASE_URL`:
   ```text
   postgresql://<user>:<password>@<host>:5432/<db>?sslmode=require
   ```
3. Ensure `EMBEDDING_DIM` (`<= 2000` for HNSW `vector_cosine_ops`) matches both your schema migration and your embedding model output dimension.

## 10. Database Migration, Backup & Restoration

### Apply & Verify Schema Migrations

```bash
python scripts/migrate.py           # from project root
python scripts/migrate.py --check   # verify schema is current (exit 1 if pending)
```
Inside the `backend/` working directory (or Docker container `/app/backend`):
```bash
python -m app.db.migrate            # apply pending migrations
python -m app.db.migrate --if-postgres  # no-op unless DATABASE_URL is PostgreSQL
```
The server checks migration checksums on startup (`ensure_schema_current`) and refuses to boot if migrations are pending.

### Migrate Existing SQLite + Chroma Data to PostgreSQL

```bash
python scripts/migrate_sqlite_chroma_to_postgres.py --dry-run
python scripts/migrate_sqlite_chroma_to_postgres.py
```

### Backup & Restoration (`pg_dump` / `pg_restore`)

Always take a verified backup before upgrades or maintenance on production data:

```bash
# Compressed custom-format backup (excludes credentials from shell history via .pgpass or PGPASSWORD env)
pg_dump --format=custom --no-owner --no-acl --dbname="$DATABASE_URL" --file="marginalia_backup_$(date +%F).dump"

# Restore into a prepared target database
pg_restore --clean --if-exists --no-owner --no-acl --dbname="$TARGET_DATABASE_URL" marginalia_backup_YYYY-MM-DD.dump
python scripts/migrate.py --database-url "$TARGET_DATABASE_URL" --check
```

## 11. Provider Configuration

Switch providers purely through environment variables:

| Role | Provider | Recommended Model | Auth Header Sent |
|---|---|---|---|
| LLM | `gemini` | `gemini-flash-lite-latest` | `x-goog-api-key` |
| LLM | `openai` | `gpt-4o-mini` (or compatible) | `Authorization: Bearer` |
| LLM | `anthropic` | `claude-sonnet-4-20250514` | `x-api-key` + `anthropic-version` |
| Embeddings | `gemini` | `gemini-embedding-001` (`outputDimensionality: EMBEDDING_DIM`) | `x-goog-api-key` |
| Embeddings | `openai` | `text-embedding-3-small` (`dimensions: EMBEDDING_DIM`) | `Authorization: Bearer` |

Verify live provider connectivity (once your keys are placed in `.env`):
```bash
python scripts/verify_live_provider.py
```

## 12. Running Tests

### Offline Backend & Mocked Provider Suite (SQLite + ChromaDB)
```bash
pytest -v
python scripts/scan_secrets.py
```
Covers auth isolation, chunking, upload validation, prompt injection defense, mocked Gemini/OpenAI/Anthropic provider adapters (`tests/test_providers.py`), citation reconstruction, reliability, security headers/CORS, and Postgres unit tests (`141 passed, 4 skipped` without `TEST_DATABASE_URL`).

### Full Suite Including Live PostgreSQL + pgvector Integration
```bash
docker compose up -d db --wait
# Windows PowerShell example:
$env:TEST_DATABASE_URL="postgresql://marginalia:marginalia@127.0.0.1:55433/marginalia"
pytest -v
```
When `TEST_DATABASE_URL` is set, all 11 tests in `tests/test_postgres.py` execute against isolated temporary schemas (`145/145` total tests).

### UI Smoke Test (`tests/ui`)
Start the app (with SQLite or PostgreSQL + `scripts/fake_llm_server.py`), then run from `tests/ui`:
```bash
cd tests/ui
npm install
UI_BASE=http://127.0.0.1:8000 npm test
```

### Live Provider Verification (Requires Real API Keys in `.env`)
```bash
python scripts/verify_live_provider.py
```

## 13. Docker Instructions

**Database only (for local dev):**
```bash
docker compose up -d db --wait
```

**Full Compose stack (PostgreSQL + auto-migration + FastAPI app):**
```bash
# Ensure .env exists with JWT_SECRET, LLM_*, EMBEDDING_*, ALLOWED_HOSTS, CORS_ORIGINS
docker compose --profile app up --build
```

**Build production container directly:**
```bash
docker build -t marginalia-rag .
```
The image runs as non-root `appuser` (`uid 10001`), sets `APP_ENV=production` and `DATA_DIR=/data`, exposes `8000`, and defines a Docker `HEALTHCHECK` against `/api/health`.

## 14. Production Deployment (Render / Container Hosting)

A Render Blueprint is provided in [render.yaml](./render.yaml):

1. Provision a managed PostgreSQL database with `pgvector` support (Render Postgres, Supabase, Neon, or RDS).
2. Deploy the Docker web service (`./Dockerfile`):
   - **Pre-deploy command:** `python -m app.db.migrate --if-postgres`
   - **Health check path:** `/api/health` (readiness probe: `/api/health/ready`)
   - **Graceful shutdown:** Uvicorn lifespan closes `httpx.AsyncClient` and PostgreSQL `ConnectionPool` cleanly on `SIGTERM`.
3. Set secrets in your hosting dashboard (never in Git):
   - `APP_ENV=production`
   - `TRUSTED_PROXY_COUNT=1`
   - `JWT_SECRET=<32+-char random secret>`
   - `DATABASE_URL=postgresql://...?sslmode=require`
   - `ALLOWED_HOSTS=<your-service.onrender.com>`
   - `CORS_ORIGINS=https://<your-service.onrender.com>`
   - `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY`
   - `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`, `EMBEDDING_API_KEY`, `EMBEDDING_DIM=1024`
4. Terminate TLS at the platform proxy (HSTS headers are sent automatically in `production`).
5. Verify startup without exposing secrets:
   - `GET /api/health` — liveness
   - `GET /api/health/ready` — PostgreSQL and vector-store readiness
   - `GET /api/health/configuration` — safe LLM, embedding, and database configuration status

`LLM_BASE_URL` is optional for OpenAI-compatible providers. `EMBEDDING_BASE_URL` is optional for custom OpenAI-compatible embedding endpoints.

> **Note:** While storage is shared in PostgreSQL + `pgvector`, rate limiting (`SlidingWindowLimiter`) and upload concurrency (`asyncio.Semaphore`) are process-local. Run a single web instance or move rate limiting to Redis before scaling out horizontally.

## 15. API Endpoint Documentation

All routes except `/api/health`, `/api/health/ready`, `/api/auth/register`, and `/api/auth/login` require `Authorization: Bearer <JWT>`. Errors return `{"error": {"code", "message", "request_id"}}`.

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/auth/register` | Create account (validates username pattern + >= 10 char password); returns JWT + user |
| `POST` | `/api/auth/login` | Authenticate with lockout protection; returns JWT + user |
| `GET` | `/api/auth/me` | Return current authenticated user |
| `POST` | `/api/documents/upload` | Multipart upload (`file`); validates synchronously and returns `202` (`processing`) |
| `GET` | `/api/documents` | List caller's documents (`processing` / `ready` / `failed`) |
| `DELETE` | `/api/documents/{document_id}` | Delete document registry entry and all vectors (`404` on foreign IDs) |
| `GET` | `/api/documents/{document_id}/sources` | Return indexed page/chunk identifiers for an owned document |
| `POST` | `/api/query` | Ask a question (`{"question", "document_ids"?}`); returns answer, `grounding`, and `sources` |
| `GET` | `/api/health` | Liveness check (`{"status": "healthy", "service": "rag-api"}`) |
| `GET` | `/api/health/ready` | Dependency readiness (`database`, `vector_store`: `"ok"` or `"unavailable"`) |

## 16. Security Architecture

| Threat | Implemented Control |
|---|---|
| Key exposure | Server-only env vars (`SecretStr`), keys sent in provider headers only, JSON log redaction (`sk-*`, `AIza*`, JWTs, Bearer headers, Postgres DSN passwords), `scripts/scan_secrets.py`, `.env` git-ignored |
| Malicious upload | Extension + declared Content-Type checks, `%PDF-` magic bytes, strict UTF-8 text decoding, streaming size cap, encrypted PDF & heuristic active-PDF rejection, page/char limits, UUID temp files deleted in `finally` |
| Path traversal | Client filename never used on disk; separators, `..`, and control chars rejected; sanitized display filename |
| Prompt injection | Per-request random marker token + system canary token; delimiter lookalikes neutralized; untrusted excerpts isolated from question and system prompt |
| Hallucination & fake citations | Low-relevance queries short-circuit before LLM call; citations mapped strictly from stored metadata; unverified page claims scrubbed |
| Cross-user access | 3-layer enforcement: owner-scoped SQL queries (`WHERE user_id = ...`), mandatory `user_id` filter in vector queries, post-retrieval verification, `ON DELETE CASCADE`, uniform `404` responses |
| Auth & browser security | `scrypt` hashes, lockout tracker, pinned `HS256` JWT claims, `sessionStorage`-only token storage, CSP, `X-Frame-Options: DENY`, `nosniff`, HSTS in prod, zero `innerHTML` |

## 17. Known Limitations

- **Live cloud LLM/embedding calls:** External Gemini, OpenAI, and Anthropic endpoints have not been executed against live provider APIs in this workspace due to absent API credentials; request/response contracts are verified via mocked HTTP transport tests (`tests/test_providers.py`) and local end-to-end tests (`scripts/fake_llm_server.py`).
- **Single-instance rate limiting:** Rate limiters and login lockout trackers run in-memory; multi-worker horizontal scaling requires moving that state to Redis.
- **No OCR:** Image-only/scanned PDFs return a `422 NO_EXTRACTABLE_TEXT` message rather than running OCR.
- **In-process PDF parsing:** `pypdf` runs with page, text, and timeout caps inside the API worker rather than a sandboxed OS subprocess.
- **Dimension lock per index:** Switching embedding models or `EMBEDDING_DIM` requires clearing/recreating the vector column/index and re-uploading documents (mismatches fail fast at startup).
