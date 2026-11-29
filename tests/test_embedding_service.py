"""Tests for EmbeddingService with mocked FastEmbed models (zero downloads)."""

from pathlib import Path

import numpy as np
import pytest

from app.core.errors import EmbeddingBackendError
from app.services.embedding_service import EmbeddingService


def test_embedding_service_initializes_forwards_cache_dir_and_converts_numpy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify FastEmbed init receives cache_dir and NumPy vectors convert to list[float]."""
    init_calls: list[dict[str, object]] = []

    class MockTextEmbedding:
        embedding_size = 3

        def __init__(self, *, model_name: str, cache_dir: str | None = None) -> None:
            init_calls.append({"model_name": model_name, "cache_dir": cache_dir})

        def passage_embed(self, texts: list[str]) -> list[np.ndarray]:
            return [np.array([1.0, 2.0, float(idx)], dtype=np.float32) for idx, _ in enumerate(texts)]

        def query_embed(self, texts: list[str]) -> list[np.ndarray]:
            return [np.array([0.5, 0.25, 0.75], dtype=np.float32) for _ in texts]

    monkeypatch.setattr("fastembed.TextEmbedding", MockTextEmbedding)

    cache_path = tmp_path / "fastembed_cache"
    service = EmbeddingService(
        model_name="BAAI/bge-small-en-v1.5",
        cache_dir=cache_path,
    )
    service.initialize()

    assert service.is_ready is True
    assert service.dimension == 3
    assert cache_path.is_dir()
    assert init_calls == [
        {"model_name": "BAAI/bge-small-en-v1.5", "cache_dir": str(cache_path)}
    ]

    doc_vectors = service.embed_documents(["doc one", "doc two"])
    assert len(doc_vectors) == 2
    assert isinstance(doc_vectors[0], list)
    assert all(isinstance(val, float) for val in doc_vectors[0])

    query_vector = service.embed_query("reset password")
    assert isinstance(query_vector, list)
    assert all(isinstance(val, float) for val in query_vector)
    assert query_vector == pytest.approx([0.5, 0.25, 0.75])


def test_embedding_service_derives_dimension_without_embedding_size_attr() -> None:
    """Verify dynamic dimension derivation falls back to probing embed_query."""

    class MinimalEmbedModel:
        def embed(self, texts: list[str]) -> list[np.ndarray]:
            return [np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32) for _ in texts]

    service = EmbeddingService(
        model_name="custom/model",
        model=MinimalEmbedModel(),
    )
    assert service.dimension == 4


def test_embedding_service_wraps_failures_safely(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify FastEmbed startup/runtime errors raise EmbeddingBackendError cleanly."""

    def failing_text_embedding(**kwargs: object) -> None:
        raise RuntimeError("secret-internal-download-failure")

    monkeypatch.setattr("fastembed.TextEmbedding", failing_text_embedding)

    service = EmbeddingService(model_name="BAAI/bge-small-en-v1.5")
    with pytest.raises(EmbeddingBackendError) as exc_info:
        service.initialize()

    assert "secret-internal-download-failure" not in exc_info.value.message
