"""Application configuration.

Everything sensitive comes from environment variables (or a local, git-ignored
.env file). Nothing in this module has a real secret as a default, and secrets
are held as ``SecretStr`` so they are masked if a Settings object is ever
printed or logged by accident.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ConfigError(RuntimeError):
    """Required configuration is missing or unsafe. Messages name variables, never values."""


def _csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- application -------------------------------------------------------
    app_env: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    allowed_hosts: str = "localhost,127.0.0.1"
    cors_origins: str = "http://localhost:5173"
    trusted_proxy_count: int = 0
    frontend_dir: str = ""

    # --- auth ----------------------------------------------------------------
    jwt_secret: SecretStr = SecretStr("")
    jwt_secret_key: SecretStr = SecretStr("")
    jwt_expire_minutes: int = 60
    allow_registration: bool = True
    login_max_failures: int = 5
    login_lockout_seconds: int = 900

    # --- storage -------------------------------------------------------------
    database_url: str = ""
    data_dir: str = ""
    db_pool_min: int = 1
    db_pool_max: int = 10
    db_connect_timeout: float = 5.0

    # --- LLM -----------------------------------------------------------------
    llm_provider: Literal["gemini", "openai", "anthropic"] = "gemini"
    llm_model: str = ""
    llm_api_key: SecretStr = SecretStr("")
    gemini_api_key: SecretStr = SecretStr("")
    llm_base_url: str = ""
    llm_timeout_seconds: float = 45.0
    llm_max_output_tokens: int = 1024
    llm_temperature: float = 0.0
    llm_max_retries: int = 2

    # --- embeddings ----------------------------------------------------------
    embedding_provider: Literal["gemini", "openai", "local"] = "gemini"
    embedding_model: str = ""
    embedding_api_key: SecretStr = SecretStr("")
    embedding_base_url: str = ""
    embedding_dim: int = 1024
    embedding_timeout_seconds: float = 30.0
    embedding_batch_size: int = 64

    # --- retrieval -----------------------------------------------------------
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 5
    similarity_threshold: float = 0.25
    max_context_chars: int = 12000

    # --- upload limits -------------------------------------------------------
    max_upload_mb: float = 10.0
    max_pdf_pages: int = 300
    max_extracted_chars: int = 1_500_000
    max_documents_per_user: int = 20
    extraction_timeout_seconds: float = 30.0
    max_json_body_bytes: int = 65_536
    max_concurrent_indexing: int = 2

    # --- rate limits (requests / minute) --------------------------------------
    rate_limit_auth_per_minute: int = 10
    rate_limit_upload_per_minute: int = 6
    rate_limit_query_per_minute: int = 20
    rate_limit_default_per_minute: int = 120

    @field_validator("llm_max_output_tokens", mode="before")
    @classmethod
    def _blank_llm_max_output_tokens(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return 1024
        return value

    @model_validator(mode="after")
    def _sanity(self) -> "Settings":
        if not self.jwt_secret.get_secret_value() and self.jwt_secret_key.get_secret_value():
            self.jwt_secret = self.jwt_secret_key
        if not self.llm_api_key.get_secret_value() and self.llm_provider == "gemini" and self.gemini_api_key.get_secret_value():
            self.llm_api_key = self.gemini_api_key
        if not 100 <= self.chunk_size <= 8000:
            raise ValueError("CHUNK_SIZE must be between 100 and 8000")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE")
        if not 1 <= self.top_k <= 20:
            raise ValueError("TOP_K must be between 1 and 20")
        if not 0.0 <= self.similarity_threshold <= 1.0:
            raise ValueError("SIMILARITY_THRESHOLD must be between 0 and 1")
        if not 0 < self.max_upload_mb <= 50:
            raise ValueError("MAX_UPLOAD_MB must be between 0 and 50")
        if not 1 <= self.embedding_dim <= 4096:
            raise ValueError("EMBEDDING_DIM must be between 1 and 4096")
        if not 1 <= self.db_pool_min <= self.db_pool_max <= 100:
            raise ValueError("DB_POOL_MIN and DB_POOL_MAX must satisfy 1 <= min <= max <= 100")
        if not 1.0 <= self.db_connect_timeout <= 60.0:
            raise ValueError("DB_CONNECT_TIMEOUT must be between 1 and 60 seconds")
        return self

    # --- derived values --------------------------------------------------------
    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith(("postgresql://", "postgres://"))

    @property
    def normalized_database_url(self) -> str:
        if self.database_url.startswith("postgres://"):
            return "postgresql://" + self.database_url[len("postgres://"):]
        return self.database_url

    @property
    def cors_origin_list(self) -> list[str]:
        return _csv(self.cors_origins)

    @property
    def allowed_host_list(self) -> list[str]:
        return _csv(self.allowed_hosts)

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    @property
    def data_path(self) -> Path:
        return Path(self.data_dir).expanduser().resolve() if self.data_dir else PROJECT_ROOT / "data"

    @property
    def db_path(self) -> Path:
        if not self.database_url:
            return self.data_path / "app.db"
        prefix = "sqlite:///"
        raw = self.database_url[len(prefix):]
        path = Path(raw).expanduser()
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def chroma_path(self) -> Path:
        return self.data_path / "chroma"

    @property
    def tmp_upload_path(self) -> Path:
        # Private working directory: never inside the frontend / static tree.
        return self.data_path / "tmp_uploads"

    @property
    def frontend_path(self) -> Path:
        return Path(self.frontend_dir).resolve() if self.frontend_dir else PROJECT_ROOT / "frontend"

    @property
    def effective_embedding_api_key(self) -> SecretStr:
        if self.embedding_api_key.get_secret_value():
            return self.embedding_api_key
        if self.embedding_provider == self.llm_provider and self.llm_api_key.get_secret_value():
            return self.llm_api_key
        if self.embedding_provider == "gemini" and self.gemini_api_key.get_secret_value():
            return self.gemini_api_key
        return self.embedding_api_key

    @property
    def embedding_fingerprint(self) -> str:
        return f"{self.embedding_provider}:{self.embedding_model or 'builtin'}:{self.embedding_dim}"

    # --- validation ------------------------------------------------------------
    def problems(self, *, check_llm: bool = True, check_embeddings: bool = True) -> list[str]:
        """Return human-readable configuration problems (variable names only, never values)."""
        issues: list[str] = []
        prod = self.is_production

        if self.database_url and not self.database_url.startswith(("sqlite:///", "postgresql://", "postgres://")):
            issues.append("DATABASE_URL must start with sqlite:///, postgresql://, or postgres://")
        if self.is_postgres and self.embedding_dim > 2000:
            issues.append("EMBEDDING_DIM must be <= 2000 when using PostgreSQL pgvector HNSW indexes")

        if prod:
            if not self.database_url:
                issues.append("DATABASE_URL is required for PostgreSQL in production")
            elif not self.database_url.startswith(("postgresql://", "postgres://")):
                issues.append("DATABASE_URL must use postgresql:// or postgres:// in production")
            if len(self.jwt_secret.get_secret_value()) < 32:
                issues.append("JWT_SECRET (or JWT_SECRET_KEY) must be set to a random value of at least 32 characters in production")
            if "*" in self.cors_origin_list or not self.cors_origin_list:
                issues.append("CORS_ORIGINS must list explicit origins (no '*') in production")
            if "*" in self.allowed_host_list or not self.allowed_host_list:
                issues.append("ALLOWED_HOSTS must list explicit hostnames (no '*') in production")

        if check_llm:
            if not self.llm_model:
                issues.append("LLM_MODEL is required")
            if not self.llm_api_key.get_secret_value():
                issues.append(
                    "LLM_API_KEY (or GEMINI_API_KEY when LLM_PROVIDER=gemini) is required"
                    if self.llm_provider == "gemini"
                    else "LLM_API_KEY is required"
                )
            issues += self._url_problem("LLM_BASE_URL", self.llm_base_url)

        if check_embeddings and self.embedding_provider != "local":
            if not self.embedding_model:
                issues.append("EMBEDDING_MODEL is required")
            if not self.effective_embedding_api_key.get_secret_value():
                issues.append("EMBEDDING_API_KEY (or LLM_API_KEY / GEMINI_API_KEY) is required")
            issues += self._url_problem("EMBEDDING_BASE_URL", self.embedding_base_url)
        if prod and self.embedding_provider == "local":
            issues.append("EMBEDDING_PROVIDER=local is a development stub and is not allowed in production")
        return issues

    @staticmethod
    def _url_problem(name: str, url: str) -> list[str]:
        if not url:
            return []
        local = url.startswith(("http://localhost", "http://127.0.0.1"))
        if not (url.startswith("https://") or local):
            return [f"{name} must use https:// (http:// is only allowed for localhost)"]
        return []

    def ensure_valid(self, **kwargs: bool) -> None:
        issues = self.problems(**kwargs)
        if issues:
            raise ConfigError("Invalid configuration:\n - " + "\n - ".join(issues))


def load_settings() -> Settings:
    return Settings()
