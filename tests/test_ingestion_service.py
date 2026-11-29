"""Tests for Knowledge-Base ingestion, validation, chunking, and idempotency."""

import json
from pathlib import Path

import pytest

from app.core.errors import KnowledgeBaseError
from app.services.ingestion_service import IngestionService, chunk_text, deterministic_point_id
from tests.conftest import FakeEmbeddingService, build_in_memory_qdrant_service


def test_chunk_text_splits_only_long_records() -> None:
    """Verify short texts stay intact and oversized texts chunk deterministically."""
    assert chunk_text("short note", chunk_size=100, chunk_overlap=20) == ["short note"]

    long_text = "A" * 250
    chunks = chunk_text(long_text, chunk_size=100, chunk_overlap=20)
    assert len(chunks) == 3
    assert all(len(piece) <= 100 for piece in chunks)


def test_ingestion_idempotency_and_invalid_record_handling(tmp_path: Path) -> None:
    """Verify double ingestion does not duplicate points and skips invalid/duplicate entries."""
    kb_file = tmp_path / "kb.json"
    kb_file.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "id": "rec-1",
                        "title": "Password Reset",
                        "content": "Click Forgot Password on the login page.",
                        "category": "account",
                        "source": "demo/pw",
                    },
                    {
                        "id": "rec-1",
                        "title": "Duplicate ID",
                        "content": "Should be skipped because id duplicates rec-1.",
                        "category": "account",
                        "source": "demo/dup",
                    },
                    {
                        "id": "rec-bad",
                        "title": "   ",
                        "content": "Missing title should be skipped.",
                        "category": "account",
                        "source": "demo/bad",
                    },
                    {
                        "id": "rec-long",
                        "title": "Long Policy",
                        "content": "Billing policy details. " * 20,
                        "category": "billing",
                        "source": "demo/long",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    embedding_service = FakeEmbeddingService()
    embedding_service.initialize()
    qdrant_service = build_in_memory_qdrant_service("ingest_test")
    qdrant_service.ensure_collection(embedding_service.dimension)

    ingestion_service = IngestionService(
        knowledge_base_path=kb_file,
        embedding_service=embedding_service,
        qdrant_service=qdrant_service,
        chunk_size=220,
        chunk_overlap=40,
    )

    report_1 = ingestion_service.ingest()
    report_2 = ingestion_service.ingest()

    assert report_1.total_records == 4
    assert report_1.skipped_records == 2
    assert len(report_1.errors) == 2
    assert report_1.indexed_points >= 3
    assert report_2.indexed_points == report_1.indexed_points
    assert qdrant_service.count_points() == report_1.indexed_points
    assert deterministic_point_id("rec-1", 0) == deterministic_point_id("rec-1", 0)

    qdrant_service.close()


def test_ingestion_missing_file_raises_knowledge_base_error(tmp_path: Path) -> None:
    """Verify missing knowledge-base file raises KnowledgeBaseError."""
    embedding_service = FakeEmbeddingService()
    embedding_service.initialize()
    qdrant_service = build_in_memory_qdrant_service("missing_test")

    ingestion_service = IngestionService(
        knowledge_base_path=tmp_path / "does_not_exist.json",
        embedding_service=embedding_service,
        qdrant_service=qdrant_service,
    )

    with pytest.raises(KnowledgeBaseError):
        ingestion_service.ingest()

    qdrant_service.close()
