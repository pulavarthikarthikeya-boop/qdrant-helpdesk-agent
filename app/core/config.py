"""Application configuration managed with Pydantic Settings."""

from functools import lru_cache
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

_HTTP_URL_ADAPTER = TypeAdapter(HttpUrl)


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
    retrieval_top_k: int = Field(default=5, ge=1, le=50)

    # Optional Qdrant Cloud settings for future milestones
    qdrant_url: str | None = Field(default=None)
    qdrant_api_key: SecretStr | None = Field(default=None)

    @field_validator("qdrant_url", "qdrant_api_key", mode="before")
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

        parsed = urlsplit(value)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            raise ValueError("QDRANT_URL must be a valid HTTP or HTTPS URL with a hostname.")

        _HTTP_URL_ADAPTER.validate_python(value)
        return value

    @model_validator(mode="after")
    def _validate_qdrant_cloud_settings(self) -> "Settings":
        """Require both URL and API key when Qdrant Cloud mode is selected."""
        if self.qdrant_mode == "cloud":
            if not self.qdrant_url:
                raise ValueError("QDRANT_URL must be configured when QDRANT_MODE is 'cloud'.")
            if self.qdrant_api_key is None or not self.qdrant_api_key.get_secret_value().strip():
                raise ValueError("QDRANT_API_KEY must be configured when QDRANT_MODE is 'cloud'.")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance for application dependency injection."""
    return Settings()
