"""FastAPI application factory, lifespan orchestration, and ASGI entrypoint."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import chat, health, knowledge
from app.core.config import Settings, get_settings
from app.core.errors import register_exception_handlers
from app.services.answer_service import AnswerService
from app.services.embedding_service import EmbeddingService
from app.services.ingestion_service import IngestionService
from app.services.qdrant_service import QdrantService
from app.services.retrieval_service import RetrievalService

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


def build_qdrant_service(settings: Settings) -> QdrantService:
    """Create a QdrantService from typed settings (without connecting at import time)."""
    storage_path = (
        settings.resolve_project_path(settings.qdrant_storage_path)
        if settings.qdrant_mode == "local"
        else None
    )
    return QdrantService(
        mode=settings.qdrant_mode,
        collection_name=settings.qdrant_collection_name,
        storage_path=storage_path,
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
    )


def build_embedding_service(settings: Settings) -> EmbeddingService:
    """Create an EmbeddingService from typed settings (without downloading at import time)."""
    cache_dir = (
        settings.resolve_project_path(settings.fastembed_cache_dir)
        if settings.fastembed_cache_dir
        else None
    )
    return EmbeddingService(
        model_name=settings.embedding_model,
        cache_dir=cache_dir,
    )


def create_app(
    settings: Settings | None = None,
    *,
    qdrant_service: QdrantService | None = None,
    embedding_service: EmbeddingService | None = None,
    ingestion_service: IngestionService | None = None,
    retrieval_service: RetrievalService | None = None,
    answer_service: AnswerService | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance and lifecycle."""
    active_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        active_qdrant = qdrant_service or build_qdrant_service(active_settings)
        active_embedding = embedding_service or build_embedding_service(active_settings)
        active_ingestion = ingestion_service or IngestionService(
            knowledge_base_path=active_settings.resolve_project_path(
                active_settings.knowledge_base_path
            ),
            embedding_service=active_embedding,
            qdrant_service=active_qdrant,
            chunk_size=active_settings.chunk_size,
            chunk_overlap=active_settings.chunk_overlap,
        )
        active_retrieval = retrieval_service or RetrievalService(
            embedding_service=active_embedding,
            qdrant_service=active_qdrant,
            top_k=active_settings.retrieval_top_k,
            relevance_threshold=active_settings.retrieval_relevance_threshold,
            weak_threshold=active_settings.retrieval_weak_threshold,
            max_attempts=active_settings.max_retrieval_attempts,
        )
        active_answer = answer_service or AnswerService(
            weak_threshold=active_settings.retrieval_weak_threshold,
            ollama_enabled=active_settings.ollama_enabled,
            ollama_base_url=active_settings.ollama_base_url,
            ollama_model=active_settings.ollama_model,
            ollama_timeout_seconds=active_settings.ollama_timeout_seconds,
        )

        application.state.settings = active_settings
        application.state.ready = False
        application.state.startup_error = None
        application.state.ingestion_report = None
        application.state.qdrant_service = active_qdrant
        application.state.embedding_service = active_embedding
        application.state.ingestion_service = active_ingestion
        application.state.retrieval_service = active_retrieval
        application.state.answer_service = active_answer

        try:
            active_qdrant.connect()
            active_embedding.initialize()
            active_qdrant.ensure_collection(active_embedding.dimension)
            report = active_ingestion.ingest()
            application.state.ingestion_report = report
            application.state.ready = True
            logger.info(
                "Startup complete: collection='%s', indexed_points=%d, skipped=%d",
                active_settings.qdrant_collection_name,
                report.indexed_points,
                report.skipped_records,
            )
        except Exception:
            logger.exception("Failed to initialize help-desk services during startup")
            application.state.ready = False
            application.state.startup_error = (
                "Knowledge base or vector index initialization failed."
            )
            active_qdrant.close()

        try:
            yield
        finally:
            application.state.ready = False
            active_qdrant.close()

    application = FastAPI(
        title=active_settings.app_title,
        description=active_settings.app_description,
        version=active_settings.app_version,
        lifespan=lifespan,
    )

    if settings is not None:
        application.dependency_overrides[get_settings] = lambda: active_settings

    register_exception_handlers(application)

    application.include_router(health.router)
    application.include_router(chat.router)
    application.include_router(knowledge.router)

    if STATIC_DIR.is_dir():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/", include_in_schema=False)
    async def serve_frontend() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return application


app = create_app()
