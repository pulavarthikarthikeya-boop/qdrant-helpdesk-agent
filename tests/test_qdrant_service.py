"""Tests for QdrantService local persistence, cloud config, and schema validation."""

from pathlib import Path

import pytest
from pydantic import SecretStr
from qdrant_client import QdrantClient, models

from app.core.errors import RetrievalBackendError
from app.services.qdrant_service import QdrantService


def test_local_persistence_across_reopen(tmp_path: Path) -> None:
    """Verify local Qdrant storage persists points across close and reopen without duplication."""
    storage_dir = tmp_path / "qdrant_local"
    point = models.PointStruct(
        id="11111111-1111-5111-8111-111111111111",
        vector=[1.0, 0.0, 0.0, 0.0],
        payload={
            "doc_id": "kb-001",
            "title": "Password Reset",
            "category": "account_access",
            "source": "demo",
            "content": "Reset password via Forgot Password.",
            "chunk_index": 0,
        },
    )

    service_1 = QdrantService(
        mode="local",
        collection_name="helpdesk_test",
        storage_path=storage_dir,
    )
    try:
        service_1.connect()
        service_1.ensure_collection(embedding_dimension=4)
        service_1.upsert_points([point])
        assert service_1.count_points() == 1
    finally:
        service_1.close()

    service_2 = QdrantService(
        mode="local",
        collection_name="helpdesk_test",
        storage_path=storage_dir,
    )
    try:
        service_2.connect()
        service_2.ensure_collection(embedding_dimension=4)
        assert service_2.count_points() == 1
        hits = service_2.search(query_vector=[1.0, 0.0, 0.0, 0.0], limit=3)
        assert len(hits) == 1
        assert hits[0].doc_id == "kb-001"
        assert hits[0].score == pytest.approx(1.0, abs=1e-5)
    finally:
        service_2.close()


def test_cloud_connection_does_not_fallback_to_local(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify cloud mode passes credentials cleanly and raises without falling back to local."""
    captured: dict[str, object] = {}

    class FailingCloudClient:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)
            raise RuntimeError("cloud unreachable")

    monkeypatch.setattr("app.services.qdrant_service.QdrantClient", FailingCloudClient)

    service = QdrantService(
        mode="cloud",
        collection_name="helpdesk_notes",
        storage_path=tmp_path / "must_not_be_created",
        url="https://example-cluster.cloud.qdrant.io:6333",
        api_key=SecretStr("super-secret-cloud-key"),
    )

    with pytest.raises(RetrievalBackendError) as exc_info:
        service.connect()

    assert captured["url"] == "https://example-cluster.cloud.qdrant.io:6333"
    assert captured["api_key"] == "super-secret-cloud-key"
    assert "super-secret-cloud-key" not in str(exc_info.value.message)
    assert not (tmp_path / "must_not_be_created").exists()


def test_collection_validation_rejects_dimension_and_distance_mismatches() -> None:
    """Verify existing incompatible collections fail clearly instead of being deleted."""
    mem_client = QdrantClient(":memory:")
    mem_client.create_collection(
        collection_name="bad_dim",
        vectors_config=models.VectorParams(size=8, distance=models.Distance.COSINE),
    )
    mem_client.create_collection(
        collection_name="bad_distance",
        vectors_config=models.VectorParams(size=4, distance=models.Distance.EUCLID),
    )
    mem_client.upsert(
        collection_name="bad_dim",
        points=[
            models.PointStruct(
                id="22222222-2222-5222-8222-222222222222",
                vector=[0.1] * 8,
                payload={"doc_id": "keep-me"},
            )
        ],
    )

    dim_service = QdrantService(mode="local", collection_name="bad_dim", client=mem_client)
    with pytest.raises(ValueError, match="dimension mismatch"):
        dim_service.ensure_collection(embedding_dimension=4)

    # Confirm the existing collection and its data were never deleted.
    assert mem_client.count("bad_dim", exact=True).count == 1

    dist_service = QdrantService(mode="local", collection_name="bad_distance", client=mem_client)
    with pytest.raises(ValueError, match="distance metric mismatch"):
        dist_service.ensure_collection(embedding_dimension=4)

    mem_client.close()
