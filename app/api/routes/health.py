"""Health check endpoint reporting FastAPI application liveness."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.core.config import Settings, get_settings

router = APIRouter(tags=["Health"])


class HealthResponse(BaseModel):
    """Structured response returned by the application health endpoint."""

    status: Literal["ok"] = "ok"
    service: str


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
