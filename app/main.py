"""FastAPI application factory and ASGI entrypoint."""

from fastapi import FastAPI

from app.api.routes import health
from app.core.config import Settings, get_settings


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    active_settings = settings or get_settings()

    application = FastAPI(
        title=active_settings.app_title,
        description=active_settings.app_description,
        version=active_settings.app_version,
    )

    if settings is not None:
        application.dependency_overrides[get_settings] = lambda: active_settings

    application.include_router(health.router)
    return application


app = create_app()
