"""Tests for Pydantic Settings configuration and the sample knowledge base."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from app.core.config import Settings, get_settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE_BASE_PATH = PROJECT_ROOT / "data" / "knowledge_base.json"
ENV_EXAMPLE_PATH = PROJECT_ROOT / ".env.example"

SETTINGS_ENV_VARS = (
    "APP_NAME",
    "APP_TITLE",
    "APP_DESCRIPTION",
    "APP_VERSION",
    "ENVIRONMENT",
    "QDRANT_MODE",
    "QDRANT_STORAGE_PATH",
    "QDRANT_COLLECTION_NAME",
    "EMBEDDING_MODEL",
    "RETRIEVAL_TOP_K",
    "QDRANT_URL",
    "QDRANT_API_KEY",
)


@pytest.fixture(autouse=True)
def clean_settings_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Isolate every test from host environment variables and cached settings."""
    for env_var in SETTINGS_ENV_VARS:
        monkeypatch.delenv(env_var, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_settings_defaults() -> None:
    """Verify default configuration values when no env overrides or .env are present."""
    settings = Settings(_env_file=None)

    assert settings.app_name == "qdrant-helpdesk-agent"
    assert settings.app_title == "Qdrant Help-desk Agent"
    assert settings.environment == "development"
    assert settings.qdrant_mode == "local"
    assert settings.qdrant_storage_path == ".qdrant_storage"
    assert settings.qdrant_collection_name == "helpdesk_notes"
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.retrieval_top_k == 5
    assert settings.qdrant_url is None
    assert settings.qdrant_api_key is None


def test_settings_environment_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify environment variables override defaults and mask SecretStr values."""
    secret_value = "test-placeholder-key"
    monkeypatch.setenv("APP_NAME", "helpdesk-override")
    monkeypatch.setenv("ENVIRONMENT", "testing")
    monkeypatch.setenv("QDRANT_MODE", "cloud")
    monkeypatch.setenv("QDRANT_STORAGE_PATH", "custom_qdrant_dir")
    monkeypatch.setenv("QDRANT_COLLECTION_NAME", "custom_collection")
    monkeypatch.setenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
    monkeypatch.setenv("RETRIEVAL_TOP_K", "8")
    monkeypatch.setenv("QDRANT_URL", "https://example-cluster.cloud.qdrant.io:6333")
    monkeypatch.setenv("QDRANT_API_KEY", secret_value)

    settings = Settings(_env_file=None)

    assert settings.app_name == "helpdesk-override"
    assert settings.environment == "testing"
    assert settings.qdrant_mode == "cloud"
    assert settings.qdrant_storage_path == "custom_qdrant_dir"
    assert settings.qdrant_collection_name == "custom_collection"
    assert settings.embedding_model == "BAAI/bge-base-en-v1.5"
    assert settings.retrieval_top_k == 8
    assert settings.qdrant_url == "https://example-cluster.cloud.qdrant.io:6333"
    assert isinstance(settings.qdrant_api_key, SecretStr)
    assert settings.qdrant_api_key.get_secret_value() == secret_value
    assert secret_value not in repr(settings)
    assert secret_value not in str(settings)
    assert secret_value not in str(settings.qdrant_api_key)


def test_settings_loads_from_dotenv_file(tmp_path: Path) -> None:
    """Verify settings load from a .env file and normalize blank optional values."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "APP_NAME=dotenv-helpdesk",
                "ENVIRONMENT=staging",
                "QDRANT_MODE=local",
                "QDRANT_STORAGE_PATH=.tmp_qdrant",
                "QDRANT_COLLECTION_NAME=support_docs",
                "EMBEDDING_MODEL=BAAI/bge-small-en-v1.5",
                "RETRIEVAL_TOP_K=3",
                "QDRANT_URL=",
                "QDRANT_API_KEY=   ",
            ]
        ),
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.app_name == "dotenv-helpdesk"
    assert settings.environment == "staging"
    assert settings.qdrant_mode == "local"
    assert settings.qdrant_storage_path == ".tmp_qdrant"
    assert settings.qdrant_collection_name == "support_docs"
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.retrieval_top_k == 3
    assert settings.qdrant_url is None
    assert settings.qdrant_api_key is None


def test_env_example_loads_cleanly() -> None:
    """Verify .env.example parses into a valid local-mode Settings instance."""
    assert ENV_EXAMPLE_PATH.is_file()
    settings = Settings(_env_file=ENV_EXAMPLE_PATH)

    assert settings.qdrant_mode == "local"
    assert settings.qdrant_url is None
    assert settings.qdrant_api_key is None


def test_settings_strips_surrounding_whitespace() -> None:
    """Verify surrounding whitespace is stripped from string settings."""
    settings = Settings(
        _env_file=None,
        app_name="  trimmed-agent  ",
        qdrant_collection_name="  trimmed_notes  ",
    )

    assert settings.app_name == "trimmed-agent"
    assert settings.qdrant_collection_name == "trimmed_notes"


@pytest.mark.parametrize(
    "field_name",
    [
        "app_name",
        "app_title",
        "app_description",
        "app_version",
        "qdrant_storage_path",
        "qdrant_collection_name",
        "embedding_model",
    ],
)
def test_settings_rejects_whitespace_only_required_fields(field_name: str) -> None:
    """Verify required string fields reject whitespace-only values after stripping."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field_name: "   "})


def test_cloud_mode_requires_url_and_api_key() -> None:
    """Verify cloud mode requires both QDRANT_URL and a non-empty QDRANT_API_KEY."""
    with pytest.raises(ValidationError, match="QDRANT_URL"):
        Settings(
            _env_file=None,
            qdrant_mode="cloud",
            qdrant_url=None,
            qdrant_api_key="valid-secret-key",
        )

    with pytest.raises(ValidationError, match="QDRANT_API_KEY"):
        Settings(
            _env_file=None,
            qdrant_mode="cloud",
            qdrant_url="https://example-cluster.cloud.qdrant.io:6333",
            qdrant_api_key=None,
        )

    with pytest.raises(ValidationError, match="QDRANT_API_KEY"):
        Settings(
            _env_file=None,
            qdrant_mode="cloud",
            qdrant_url="https://example-cluster.cloud.qdrant.io:6333",
            qdrant_api_key="   ",
        )


@pytest.mark.parametrize(
    "invalid_url",
    [
        "not-a-url",
        "ftp://example.com",
        "https://",
        "http:///missing-host",
        "https://example.com:99999",
    ],
)
def test_invalid_qdrant_urls_are_rejected(invalid_url: str) -> None:
    """Verify invalid QDRANT_URL values are rejected in both cloud and local modes."""
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            qdrant_mode="cloud",
            qdrant_url=invalid_url,
            qdrant_api_key="valid-secret-key",
        )

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            qdrant_mode="local",
            qdrant_url=invalid_url,
        )


@pytest.mark.parametrize(
    "valid_url",
    [
        "https://example-cluster.cloud.qdrant.io:6333",
        "http://localhost:6333",
    ],
)
def test_valid_cloud_configuration_and_secret_masking(valid_url: str) -> None:
    """Verify valid cloud settings keep string URL compatibility and mask secrets."""
    secret_value = "qdrant-cloud-secret-123"
    settings = Settings(
        _env_file=None,
        qdrant_mode="cloud",
        qdrant_url=f"  {valid_url}  ",
        qdrant_api_key=secret_value,
    )

    assert settings.qdrant_mode == "cloud"
    assert settings.qdrant_url == valid_url
    assert isinstance(settings.qdrant_api_key, SecretStr)
    assert settings.qdrant_api_key.get_secret_value() == secret_value
    assert secret_value not in repr(settings)
    assert secret_value not in str(settings)
    assert secret_value not in str(settings.model_dump())


def test_settings_other_validation_errors() -> None:
    """Verify clear validation errors for out-of-range or invalid literal values."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, retrieval_top_k=0)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, environment="invalid-env")  # type: ignore[arg-type]


def test_sample_knowledge_base_is_valid_and_complete() -> None:
    """Verify data/knowledge_base.json is valid JSON with synthetic notice and required fields."""
    assert KNOWLEDGE_BASE_PATH.is_file(), "data/knowledge_base.json must exist"

    raw_text = KNOWLEDGE_BASE_PATH.read_text(encoding="utf-8")
    data = json.loads(raw_text)

    assert isinstance(data, dict)
    synthetic_notice = data.get("synthetic_notice")
    assert isinstance(synthetic_notice, str)
    assert "synthetic" in synthetic_notice.lower()

    records = data.get("records")
    assert isinstance(records, list)
    assert len(records) >= 6

    required_fields = ("id", "title", "content", "category", "source")
    seen_ids: set[str] = set()

    for record in records:
        assert isinstance(record, dict)
        for field in required_fields:
            value = record.get(field)
            assert isinstance(value, str), f"Field '{field}' must be a string"
            assert value.strip(), f"Field '{field}' must be non-empty"
        record_id = record["id"]
        assert record_id not in seen_ids, f"Duplicate record id: {record_id}"
        seen_ids.add(record_id)
