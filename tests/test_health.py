"""Tests for FastAPI application initialization, health, and readiness endpoints."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import app, create_app
from tests.conftest import FakeEmbeddingService, build_in_memory_qdrant_service, patch_in_memory_backends


@pytest.fixture(autouse=True)
def isolate_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent module-level app lifespan tests from touching disk storage or downloading models."""
    patch_in_memory_backends(monkeypatch)


def test_module_level_app_smoke() -> None:
    """Smoke-test the module-level ASGI app exposed at app.main:app."""
    assert isinstance(app, FastAPI)
    assert isinstance(app.title, str) and app.title.strip()

    with TestClient(app) as client:
        health_response = client.get("/health")
        assert health_response.status_code == 200
        health_payload = health_response.json()
        assert health_payload["status"] == "ok"
        assert isinstance(health_payload["service"], str)
        assert health_payload["service"].strip()
        assert "qdrant" not in health_payload
        assert "database" not in health_payload

        openapi_response = client.get("/openapi.json")
        assert openapi_response.status_code == 200
        openapi_schema = openapi_response.json()
        assert openapi_schema["info"]["title"] == app.title
        assert "/health" in openapi_schema["paths"]
        assert "/ready" in openapi_schema["paths"]
        assert "/api/chat" in openapi_schema["paths"]

        docs_response = client.get("/docs")
        assert docs_response.status_code == 200


def test_default_health_and_docs_with_clean_injected_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify default /health and OpenAPI metadata via clean injected Settings."""
    for env_var in ("APP_NAME", "APP_TITLE", "APP_DESCRIPTION", "APP_VERSION"):
        monkeypatch.delenv(env_var, raising=False)

    clean_settings = Settings(_env_file=None)
    clean_app = create_app(
        settings=clean_settings,
        qdrant_service=build_in_memory_qdrant_service(clean_settings.qdrant_collection_name),
        embedding_service=FakeEmbeddingService(clean_settings.embedding_model),
    )

    with TestClient(clean_app) as client:
        health_response = client.get("/health")
        assert health_response.status_code == 200
        payload = health_response.json()
        assert payload == {
            "status": "ok",
            "service": "qdrant-helpdesk-agent",
        }
        assert "qdrant" not in payload
        assert "database" not in payload

        openapi_response = client.get("/openapi.json")
        assert openapi_response.status_code == 200
        openapi_schema = openapi_response.json()
        assert openapi_schema["info"]["title"] == "Qdrant Help-desk Agent"
        assert "/health" in openapi_schema["paths"]

        docs_response = client.get("/docs")
        assert docs_response.status_code == 200


def test_health_and_openapi_reflect_custom_injected_settings() -> None:
    """Verify create_app uses injected settings without mutating global cache."""
    custom_settings = Settings(
        _env_file=None,
        app_name="custom-helpdesk-service",
        app_title="Custom Helpdesk Title",
    )
    custom_app = create_app(
        settings=custom_settings,
        qdrant_service=build_in_memory_qdrant_service(custom_settings.qdrant_collection_name),
        embedding_service=FakeEmbeddingService(custom_settings.embedding_model),
    )

    with TestClient(custom_app) as client:
        health_response = client.get("/health")
        assert health_response.status_code == 200
        assert health_response.json() == {
            "status": "ok",
            "service": "custom-helpdesk-service",
        }

        openapi_response = client.get("/openapi.json")
        assert openapi_response.status_code == 200
        assert openapi_response.json()["info"]["title"] == "Custom Helpdesk Title"
