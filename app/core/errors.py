"""Centralized domain exceptions and FastAPI JSON error handlers."""

import logging
import re
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)

_HTTP_STATUS_TO_CODE: dict[int, str] = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    422: "validation_error",
    429: "rate_limited",
    500: "internal_server_error",
    503: "service_unavailable",
}

_SAFE_HTTP_MESSAGES: dict[int, str] = {
    400: "The request could not be processed.",
    401: "Authentication is required.",
    403: "You do not have permission to access this resource.",
    404: "The requested resource was not found.",
    405: "HTTP method not allowed for this endpoint.",
    409: "The request conflicts with the current resource state.",
    422: "Request validation failed. Please check your input fields.",
    429: "Too many requests. Please try again shortly.",
    500: "An unexpected internal error occurred. Please try again later.",
    503: "The requested service is temporarily unavailable.",
}

_PATH_OR_SECRET_PATTERN = re.compile(
    r"([a-zA-Z]:\\|/(?:app|usr|var|home|tmp|etc|Users)/|Traceback|api[_-]?key|token|secret)",
    re.IGNORECASE,
)


class AppError(Exception):
    """Base application error carrying a safe client-facing error envelope."""

    def __init__(self, *, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class ServiceNotReadyError(AppError):
    """Raised when startup initialization is incomplete or failed."""

    def __init__(
        self,
        message: str = "The knowledge base and retrieval services are not ready yet.",
    ) -> None:
        super().__init__(status_code=503, code="service_not_ready", message=message)


class RetrievalBackendError(AppError):
    """Raised when Qdrant operations fail at runtime."""

    def __init__(
        self,
        message: str = "The vector retrieval service is temporarily unavailable.",
    ) -> None:
        super().__init__(status_code=503, code="service_unavailable", message=message)


class EmbeddingBackendError(AppError):
    """Raised when FastEmbed initialization or inference fails."""

    def __init__(
        self,
        message: str = "The text embedding service is temporarily unavailable.",
    ) -> None:
        super().__init__(status_code=503, code="service_unavailable", message=message)


class KnowledgeBaseError(AppError):
    """Raised when loading or parsing the knowledge base fails unexpectedly."""

    def __init__(
        self,
        message: str = "Failed to load the knowledge base.",
    ) -> None:
        super().__init__(status_code=500, code="knowledge_base_error", message=message)


def build_error_payload(
    *,
    code: str,
    message: str,
    details: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Build the standardized JSON error response envelope."""
    error_obj: dict[str, Any] = {
        "code": code,
        "message": message,
    }
    if details:
        error_obj["details"] = details
    return {"error": error_obj}


def _sanitize_http_message(status_code: int, detail: object) -> str:
    """Return a safe client-facing message for an HTTPException without leaking internals."""
    default_message = _SAFE_HTTP_MESSAGES.get(
        status_code,
        "An unexpected internal error occurred. Please try again later."
        if status_code >= 500
        else "The request could not be processed.",
    )

    if status_code >= 500 or status_code in {404, 405}:
        return default_message

    if isinstance(detail, str):
        cleaned = detail.strip()
        if cleaned and not _PATH_OR_SECRET_PATTERN.search(cleaned):
            return cleaned

    return default_message


def register_exception_handlers(app: FastAPI) -> None:
    """Register centralized JSON exception handlers on the FastAPI application."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        logger.warning(
            "Handled domain error (%s, HTTP %s) on %s %s",
            exc.code,
            exc.status_code,
            request.method,
            request.url.path,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=build_error_payload(code=exc.code, message=exc.message),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        status_code = exc.status_code
        code = _HTTP_STATUS_TO_CODE.get(
            status_code,
            "internal_server_error" if status_code >= 500 else "http_error",
        )
        message = _sanitize_http_message(status_code, exc.detail)
        if status_code >= 500:
            logger.error(
                "HTTP %s error on %s %s",
                status_code,
                request.method,
                request.url.path,
            )
        return JSONResponse(
            status_code=status_code,
            content=build_error_payload(code=code, message=message),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        details: list[dict[str, str]] = []
        for err in exc.errors():
            loc_parts = [str(part) for part in err.get("loc", ()) if part != "body"]
            field_name = ".".join(loc_parts) if loc_parts else "request"
            raw_msg = str(err.get("msg", "Invalid value.")).strip()
            safe_msg = (
                "Invalid value."
                if _PATH_OR_SECRET_PATTERN.search(raw_msg)
                else raw_msg
            )
            details.append({"field": field_name, "message": safe_msg})

        return JSONResponse(
            status_code=422,
            content=build_error_payload(
                code="validation_error",
                message="Request validation failed. Please check your input fields.",
                details=details,
            ),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_exception(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.exception(
            "Unhandled exception on %s %s",
            request.method,
            request.url.path,
            exc_info=exc,
        )
        return JSONResponse(
            status_code=500,
            content=build_error_payload(
                code="internal_server_error",
                message="An unexpected internal error occurred. Please try again later.",
            ),
        )
