"""Idempotent knowledge-base loader, validator, chunker, and Qdrant ingestion."""

import json
import logging
import uuid
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from qdrant_client import models

from app.core.errors import KnowledgeBaseError
from app.models.schemas import IngestionReport, KnowledgeRecord
from app.services.embedding_service import EmbeddingService
from app.services.qdrant_service import QdrantService

logger = logging.getLogger(__name__)


def deterministic_point_id(doc_id: str, chunk_index: int) -> str:
    """Return a deterministic UUIDv5 string for idempotent Qdrant upserts."""
    stable_key = f"qdrant-helpdesk-agent:{doc_id}#chunk-{chunk_index}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, stable_key))


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split oversized content deterministically with overlap while keeping short text intact."""
    cleaned = text.strip()
    if len(cleaned) <= chunk_size:
        return [cleaned]

    step = chunk_size - chunk_overlap
    if step <= 0:
        raise ValueError("chunk_overlap must be strictly less than chunk_size.")

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(cleaned):
            break
        start += step

    return chunks


class IngestionService:
    """Loads knowledge_base.json, validates records, embeds chunks, and upserts to Qdrant."""

    def __init__(
        self,
        *,
        knowledge_base_path: Path,
        embedding_service: EmbeddingService,
        qdrant_service: QdrantService,
        chunk_size: int = 1500,
        chunk_overlap: int = 150,
    ) -> None:
        self.knowledge_base_path = knowledge_base_path
        self.embedding_service = embedding_service
        self.qdrant_service = qdrant_service
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _load_raw_records(self) -> list[Any]:
        if not self.knowledge_base_path.is_file():
            raise KnowledgeBaseError("Knowledge-base dataset file was not found.")

        try:
            raw_data = json.loads(self.knowledge_base_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.exception("Failed to read knowledge base JSON")
            raise KnowledgeBaseError("Knowledge-base dataset contains invalid JSON.") from exc

        if isinstance(raw_data, dict):
            records = raw_data.get("records")
        elif isinstance(raw_data, list):
            records = raw_data
        else:
            records = None

        if not isinstance(records, list):
            raise KnowledgeBaseError(
                "Knowledge-base dataset must be a list or contain a 'records' array."
            )

        return records

    @staticmethod
    def _build_searchable_text(record: KnowledgeRecord, chunk: str) -> str:
        return (
            f"Title: {record.title}\n"
            f"Category: {record.category}\n"
            f"Source: {record.source}\n\n"
            f"{chunk}"
        )

    def ingest(self) -> IngestionReport:
        """Validate, embed, and idempotently upsert all valid knowledge-base records."""
        raw_records = self._load_raw_records()

        valid_records: list[KnowledgeRecord] = []
        seen_ids: set[str] = set()
        skipped_records = 0
        errors: list[str] = []

        for index, raw_item in enumerate(raw_records):
            if not isinstance(raw_item, dict):
                skipped_records += 1
                errors.append(f"Record at index {index} is not a JSON object.")
                continue

            try:
                record = KnowledgeRecord.model_validate(raw_item)
            except ValidationError:
                skipped_records += 1
                item_id = raw_item.get("id")
                label = str(item_id) if isinstance(item_id, str) and item_id.strip() else f"index {index}"
                errors.append(f"Record '{label}' is missing required non-empty fields.")
                continue

            if record.id in seen_ids:
                skipped_records += 1
                errors.append(f"Duplicate record id '{record.id}' was skipped.")
                continue

            seen_ids.add(record.id)
            valid_records.append(record)

        chunk_entries: list[tuple[KnowledgeRecord, int, str, str]] = []
        for record in valid_records:
            chunks = chunk_text(
                record.content,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            for chunk_idx, piece in enumerate(chunks):
                searchable = self._build_searchable_text(record, piece)
                chunk_entries.append((record, chunk_idx, piece, searchable))

        if not chunk_entries:
            return IngestionReport(
                total_records=len(raw_records),
                indexed_points=0,
                skipped_records=skipped_records,
                errors=errors,
            )

        texts_to_embed = [entry[3] for entry in chunk_entries]
        vectors = self.embedding_service.embed_documents(texts_to_embed)

        points: list[models.PointStruct] = []
        for (record, chunk_idx, piece, _), vector in zip(chunk_entries, vectors, strict=True):
            points.append(
                models.PointStruct(
                    id=deterministic_point_id(record.id, chunk_idx),
                    vector=vector,
                    payload={
                        "doc_id": record.id,
                        "chunk_index": chunk_idx,
                        "title": record.title,
                        "category": record.category,
                        "source": record.source,
                        "content": piece,
                        "full_content_length": len(record.content),
                    },
                )
            )

        self.qdrant_service.upsert_points(points)

        return IngestionReport(
            total_records=len(raw_records),
            indexed_points=len(points),
            skipped_records=skipped_records,
            errors=errors,
        )
