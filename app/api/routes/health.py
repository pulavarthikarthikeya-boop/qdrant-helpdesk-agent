"""Health liveness and readiness endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from app.core.config import Settings, get_settings
from app.models.schemas import HealthResponse, ReadinessResponse

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Application health check",
    description=(
        "Reports FastAPI application liveness only. "
        "Does not verify or assert Qdrant database connectivity."
    ),
)
async def health_check(
    settings: Annotated[Settings, Depends(get_settings)],
) -> HealthResponse:
    """Return application liveness status without claiming Qdrant connectivity."""
    return HealthResponse(status="ok", service=settings.app_name)


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="Application readiness check",
    description=(
        "Verifies that Qdrant, FastEmbed, collection validation, and initial "
        "knowledge-base ingestion completed successfully."
    ),
)
async def readiness_check(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> ReadinessResponse | JSONResponse:
    """Return HTTP 200 when all RAG services are ready, or HTTP 503 otherwise."""
    qdrant_service = getattr(request.app.state, "qdrant_service", None)
    embedding_service = getattr(request.app.state, "embedding_service", None)
    ready = bool(getattr(request.app.state, "ready", False))

    qdrant_connected = bool(qdrant_service and qdrant_service.is_connected)
    embedding_ready = bool(embedding_service and embedding_service.is_ready)

    if ready and qdrant_connected and embedding_ready:
        try:
            indexed_count = qdrant_service.count_points()
            return ReadinessResponse(
                status="ready",
                qdrant_connected=True,
                embedding_ready=True,
                collection_name=settings.qdrant_collection_name,
                indexed_count=indexed_count,
                message="Qdrant, FastEmbed, and the knowledge base are ready.",
            )
        except Exception:
            ready = False

    safe_message = str(
        getattr(
            request.app.state,
            "startup_error",
            None,
        )
        or "Application services are initializing or temporarily unavailable."
    )
    payload = ReadinessResponse(
        status="not_ready",
        qdrant_connected=qdrant_connected,
        embedding_ready=embedding_ready,
        collection_name=settings.qdrant_collection_name,
        indexed_count=0,
        message=safe_message,
    )
    return JSONResponse(status_code=503, content=payload.model_dump())
