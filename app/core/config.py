"""Application configuration managed with Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import (
    Field,
    HttpUrl,
    SecretStr,
    TypeAdapter,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_HTTP_URL_ADAPTER = TypeAdapter(HttpUrl)


def _validate_http_url(value: str, setting_name: str) -> str:
    """Validate that a URL string uses HTTP/HTTPS and includes a hostname."""
    parsed = urlsplit(value)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"{setting_name} must be a valid HTTP or HTTPS URL with a hostname.")

    _HTTP_URL_ADAPTER.validate_python(value)
    return value


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        str_strip_whitespace=True,
    )

    # Application metadata
    app_name: str = Field(default="qdrant-helpdesk-agent", min_length=1)
    app_title: str = Field(default="Qdrant Help-desk Agent", min_length=1)
    app_description: str = Field(
        default="AI customer-support help-desk backend with Qdrant retrieval and query refinement.",
        min_length=1,
    )
    app_version: str = Field(default="0.1.0", min_length=1)
    environment: Literal["development", "testing", "staging", "production"] = "development"

    # Qdrant & embedding configuration
    qdrant_mode: Literal["local", "cloud"] = "local"
    qdrant_storage_path: str = Field(default=".qdrant_storage", min_length=1)
    qdrant_collection_name: str = Field(default="helpdesk_notes", min_length=1)
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5", min_length=1)
    fastembed_cache_dir: str | None = Field(default=None)
    knowledge_base_path: str = Field(default="data/knowledge_base.json", min_length=1)

    # Retrieval & chunking configuration
    # Cosine similarity defaults are calibrated for BAAI/bge-small-en-v1.5:
    # relevant matches typically score >= 0.70, borderline/noisy queries land in [0.58, 0.70),
    # and out-of-scope queries generally score below 0.58.
    retrieval_top_k: int = Field(default=5, ge=1, le=50)
    retrieval_relevance_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    retrieval_weak_threshold: float = Field(default=0.58, ge=0.0, le=1.0)
    max_retrieval_attempts: int = Field(default=2, ge=1, le=2)
    chunk_size: int = Field(default=1500, ge=200, le=10000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)

    # Optional Qdrant Cloud settings
    qdrant_url: str | None = Field(default=None)
    qdrant_api_key: SecretStr | None = Field(default=None)

    # Optional local Ollama answer synthesis (disabled by default)
    ollama_enabled: bool = Field(default=False)
    ollama_base_url: str = Field(default="http://127.0.0.1:11434", min_length=1)
    ollama_model: str = Field(default="llama3.2", min_length=1)
    ollama_timeout_seconds: float = Field(default=15.0, gt=0.0, le=120.0)

    def resolve_project_path(self, raw_path: str | Path) -> Path:
        """Resolve a relative path against the repository root rather than CWD."""
        candidate = Path(raw_path)
        if candidate.is_absolute():
            return candidate
        return (PROJECT_ROOT / candidate).resolve()

    @field_validator("qdrant_url", "qdrant_api_key", "fastembed_cache_dir", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        """Normalize blank environment values (e.g. 'QDRANT_URL=') to None."""
        if isinstance(value, str):
            stripped = value.strip()
            return stripped if stripped else None
        if isinstance(value, SecretStr):
            stripped = value.get_secret_value().strip()
            return SecretStr(stripped) if stripped else None
        return value

    @field_validator("qdrant_url", mode="after")
    @classmethod
    def _validate_qdrant_url(cls, value: str | None) -> str | None:
        """Validate that configured Qdrant URLs are HTTP(S) URLs with a hostname."""
        if value is None:
            return None
        return _validate_http_url(value, "QDRANT_URL")

    @field_validator("ollama_base_url", mode="after")
    @classmethod
    def _validate_ollama_base_url(cls, value: str) -> str:
        """Validate that OLLAMA_BASE_URL is a valid HTTP(S) URL with a hostname."""
        return _validate_http_url(value, "OLLAMA_BASE_URL")

    @model_validator(mode="after")
    def _validate_cross_field_settings(self) -> "Settings":
        """Validate Qdrant Cloud credentials, thresholds, and chunking settings."""
        if self.qdrant_mode == "cloud":
            if not self.qdrant_url:
                raise ValueError("QDRANT_URL must be configured when QDRANT_MODE is 'cloud'.")
            if self.qdrant_api_key is None or not self.qdrant_api_key.get_secret_value().strip():
                raise ValueError("QDRANT_API_KEY must be configured when QDRANT_MODE is 'cloud'.")

        if self.retrieval_weak_threshold >= self.retrieval_relevance_threshold:
            raise ValueError(
                "RETRIEVAL_WEAK_THRESHOLD must be strictly less than "
                "RETRIEVAL_RELEVANCE_THRESHOLD."
            )

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be strictly less than CHUNK_SIZE.")

        return self


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance for application dependency injection."""
    return Settings()
