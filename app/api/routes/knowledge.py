"""Knowledge-base inspection and idempotent re-ingestion endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from app.core.config import Settings, get_settings
from app.core.errors import ServiceNotReadyError
from app.models.schemas import IngestionReport, KnowledgeStatsResponse

router = APIRouter(prefix="/api/knowledge", tags=["Knowledge Base"])


@router.get(
    "/stats",
    response_model=KnowledgeStatsResponse,
    summary="Knowledge-base index statistics",
)
async def get_knowledge_stats(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> KnowledgeStatsResponse:
    """Return current Qdrant collection, embedding model, and readiness metadata."""
    ready = bool(getattr(request.app.state, "ready", False))
    qdrant_service = getattr(request.app.state, "qdrant_service", None)

    indexed_count = 0
    if ready and qdrant_service is not None and qdrant_service.is_connected:
        indexed_count = qdrant_service.count_points()

    return KnowledgeStatsResponse(
        collection_name=settings.qdrant_collection_name,
        indexed_count=indexed_count,
        embedding_model=settings.embedding_model,
        qdrant_mode=settings.qdrant_mode,
        ready=ready,
    )


@router.post(
    "/reingest",
    response_model=IngestionReport,
    summary="Re-ingest the knowledge base idempotently",
)
async def reingest_knowledge_base(request: Request) -> IngestionReport:
    """Reload, validate, embed, and idempotently upsert knowledge-base records."""
    ready = bool(getattr(request.app.state, "ready", False))
    ingestion_service = getattr(request.app.state, "ingestion_service", None)

    if not ready or ingestion_service is None:
        raise ServiceNotReadyError(
            "Cannot re-ingest because the knowledge-base backend is not ready."
        )

    report: IngestionReport = ingestion_service.ingest()
    request.app.state.ingestion_report = report
    return report
