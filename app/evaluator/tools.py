"""Qdrant tool wrappers for the HiDevs evaluator backed by project services."""

import json
import re
from threading import Lock
from typing import Any

import qdrant_client
from qdrant_client import models

from app.core.config import Settings, get_settings
from app.models.schemas import KnowledgeRecord
from app.services.embedding_service import EmbeddingService
from app.services.ingestion_service import chunk_text, deterministic_point_id
from app.services.qdrant_service import QdrantService

_EMBEDDING_LOCK = Lock()
_EMBEDDING_CACHE: dict[tuple[str, str | None], EmbeddingService] = {}

_TOOL_QDRANT_LOCK = Lock()
_DEFAULT_TOOL_QDRANT: QdrantService | None = None

_HEADING_SPLIT_RE = re.compile(r"(?m)^(?=#{1,3}\s+)")
_ID_LINE_RE = re.compile(r"^\s*\[?([A-Za-z][A-Za-z0-9_-]{0,15})\]?\s*:\s+(.+)$")


def get_shared_embedding_service(settings: Settings | None = None) -> EmbeddingService:
    """Return a lazily initialized, cached EmbeddingService for evaluator runs."""
    active_settings = settings or get_settings()
    cache_dir = (
        str(active_settings.resolve_project_path(active_settings.fastembed_cache_dir))
        if active_settings.fastembed_cache_dir
        else None
    )
    key = (active_settings.embedding_model, cache_dir)
    with _EMBEDDING_LOCK:
        service = _EMBEDDING_CACHE.get(key)
        if service is None:
            service = EmbeddingService(
                model_name=active_settings.embedding_model,
                cache_dir=cache_dir,
            )
            _EMBEDDING_CACHE[key] = service
        return service


def _get_default_tool_qdrant_service(collection_name: str) -> QdrantService:
    """Return a standalone in-memory QdrantService when tools are called directly."""
    global _DEFAULT_TOOL_QDRANT
    with _TOOL_QDRANT_LOCK:
        if _DEFAULT_TOOL_QDRANT is None or not _DEFAULT_TOOL_QDRANT.is_connected:
            _DEFAULT_TOOL_QDRANT = QdrantService(
                mode="local",
                collection_name=collection_name,
                client=qdrant_client.QdrantClient(":memory:"),
            )
        elif _DEFAULT_TOOL_QDRANT.collection_name != collection_name:
            _DEFAULT_TOOL_QDRANT.collection_name = collection_name
        return _DEFAULT_TOOL_QDRANT


def _summarize_title(text: str, index: int) -> str:
    first_line = next((line.strip(" -#*\t") for line in text.splitlines() if line.strip()), "")
    if not first_line:
        return f"Support Note {index}"
    return first_line[:80].strip()


def _record_from_dict(item: dict[str, Any], index: int) -> KnowledgeRecord | None:
    content = str(item.get("content") or item.get("text") or item.get("note") or "").strip()
    if not content:
        return None
    record_id = str(item.get("id") or f"eval-note-{index:03d}").strip()
    title = str(item.get("title") or _summarize_title(content, index)).strip()
    category = str(item.get("category") or "support_note").strip()
    source = str(item.get("source") or record_id).strip()
    return KnowledgeRecord(
        id=record_id,
        title=title,
        content=content,
        category=category,
        source=source,
    )


def _parse_id_prefixed_lines(raw_text: str) -> list[KnowledgeRecord]:
    """Split multi-line notes prefixed with doc IDs such as 'd1: ...' into separate records."""
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    matched_count = sum(1 for line in lines if _ID_LINE_RE.match(line))
    if matched_count < 2:
        return []

    grouped: list[tuple[str, list[str]]] = []
    for line in lines:
        match = _ID_LINE_RE.match(line)
        if match:
            doc_id = match.group(1).strip()
            body = match.group(2).strip()
            grouped.append((doc_id, [body] if body else []))
        elif grouped:
            grouped[-1][1].append(line)

    records: list[KnowledgeRecord] = []
    seen_ids: set[str] = set()
    for idx, (doc_id, parts) in enumerate(grouped, start=1):
        content = " ".join(parts).strip()
        if not content:
            continue
        unique_id = doc_id if doc_id not in seen_ids else f"{doc_id}-{idx}"
        seen_ids.add(unique_id)
        records.append(
            KnowledgeRecord(
                id=unique_id,
                title=doc_id,
                content=content,
                category="support_note",
                source=doc_id,
            )
        )
    return records


def parse_notes_to_records(notes: str | list[Any]) -> list[KnowledgeRecord]:
    """Parse raw evaluator docs.notes strings or lists into validated KnowledgeRecords."""
    if isinstance(notes, list):
        records: list[KnowledgeRecord] = []
        for idx, item in enumerate(notes, start=1):
            if isinstance(item, dict):
                rec = _record_from_dict(item, idx)
                if rec is not None:
                    records.append(rec)
            elif isinstance(item, str) and item.strip():
                cleaned = item.strip()
                title = _summarize_title(cleaned, idx)
                records.append(
                    KnowledgeRecord(
                        id=f"eval-note-{idx:03d}",
                        title=title,
                        content=cleaned,
                        category="support_note",
                        source=title,
                    )
                )
        return records

    if not isinstance(notes, str):
        return []

    raw_text = notes.strip()
    if not raw_text:
        return []

    # 1. Support JSON-formatted note payloads if provided by a benchmark case.
    if raw_text[0] in {"[", "{"}:
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict) and isinstance(parsed.get("records"), list):
                return parse_notes_to_records(parsed["records"])
            if isinstance(parsed, list):
                return parse_notes_to_records(parsed)
        except json.JSONDecodeError:
            pass

    # 2. Support markdown heading-delimited notes.
    if re.search(r"(?m)^#{1,3}\s+\S", raw_text):
        sections = [sec.strip() for sec in _HEADING_SPLIT_RE.split(raw_text) if sec.strip()]
        md_records: list[KnowledgeRecord] = []
        for idx, section in enumerate(sections, start=1):
            lines = section.splitlines()
            heading = lines[0].lstrip("#").strip() if lines else ""
            body = "\n".join(lines[1:]).strip()
            content = body or heading
            if not content:
                continue
            title = heading or _summarize_title(content, idx)
            md_records.append(
                KnowledgeRecord(
                    id=f"eval-note-{idx:03d}",
                    title=title,
                    content=content,
                    category="support_note",
                    source=title,
                )
            )
        if md_records:
            return md_records

    # 3. Support line-delimited notes with explicit doc IDs (e.g., "d1: ...\nd2: ...").
    id_records = _parse_id_prefixed_lines(raw_text)
    if id_records:
        return id_records

    # 4. Split multi-paragraph notes separated by blank lines; keep single blocks intact.
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", raw_text) if part.strip()]
    para_records: list[KnowledgeRecord] = []
    for idx, para in enumerate(paragraphs, start=1):
        title = _summarize_title(para, idx)
        para_records.append(
            KnowledgeRecord(
                id=f"eval-note-{idx:03d}",
                title=title,
                content=para,
                category="support_note",
                source=title,
            )
        )
    return para_records


def qdrant_upsert(
    notes: str | list[Any],
    *,
    qdrant_service: QdrantService | None = None,
    embedding_service: EmbeddingService | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Embed and idempotently upsert docs.notes into Qdrant using project services."""
    records = parse_notes_to_records(notes)
    if not records:
        raise ValueError("docs.notes must contain at least one non-empty note.")

    active_settings = settings or get_settings()
    active_embedding = embedding_service or get_shared_embedding_service(active_settings)
    active_qdrant = qdrant_service or _get_default_tool_qdrant_service(
        active_settings.qdrant_collection_name
    )

    active_qdrant.connect()
    active_embedding.initialize()
    active_qdrant.ensure_collection(active_embedding.dimension)

    chunk_entries: list[tuple[KnowledgeRecord, int, str, str]] = []
    for record in records:
        chunks = chunk_text(
            record.content,
            chunk_size=active_settings.chunk_size,
            chunk_overlap=active_settings.chunk_overlap,
        )
        for chunk_idx, piece in enumerate(chunks):
            if record.title and record.title != record.id and not piece.startswith(record.title):
                searchable = f"{record.title}\n{piece}"
            else:
                searchable = piece
            chunk_entries.append((record, chunk_idx, piece, searchable))

    vectors = active_embedding.embed_documents([entry[3] for entry in chunk_entries])
    points = [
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
        for (record, chunk_idx, piece, _), vector in zip(chunk_entries, vectors, strict=True)
    ]

    active_qdrant.upsert_points(points)
    return {
        "collection": active_qdrant.collection_name,
        "records_parsed": len(records),
        "points_upserted": len(points),
    }


def qdrant_search(
    query: str,
    *,
    limit: int | None = None,
    score_threshold: float | None = None,
    qdrant_service: QdrantService | None = None,
    embedding_service: EmbeddingService | None = None,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """Search Qdrant for question.text using project FastEmbed + query_points services."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("question.text must be a non-empty string.")

    active_settings = settings or get_settings()
    active_embedding = embedding_service or get_shared_embedding_service(active_settings)
    active_qdrant = qdrant_service or _get_default_tool_qdrant_service(
        active_settings.qdrant_collection_name
    )

    active_qdrant.connect()
    active_embedding.initialize()
    active_qdrant.ensure_collection(active_embedding.dimension)

    query_vector = active_embedding.embed_query(query.strip())
    chunks = active_qdrant.search(
        query_vector=query_vector,
        limit=limit or active_settings.retrieval_top_k,
        score_threshold=score_threshold,
    )
    return [chunk.model_dump() for chunk in chunks]
