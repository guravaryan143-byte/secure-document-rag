# One container serves the API and the static UI. Mount a persistent volume at /data (SQLite + Chroma live there).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY backend ./backend
COPY frontend ./frontend

# Run as an unprivileged user; the only writable path is the data volume.
RUN useradd --uid 10001 --create-home appuser && mkdir /data && chown appuser /data
USER appuser

ENV APP_ENV=production DATA_DIR=/data
WORKDIR /app/backend
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"

# Secrets (JWT_SECRET, LLM_API_KEY, ...) are injected at runtime by the platform - never baked into the image.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-server-header"]
