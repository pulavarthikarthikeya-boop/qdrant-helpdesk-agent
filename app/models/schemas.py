"""Pydantic v2 schemas for API requests, responses, retrieval, and errors."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class HealthResponse(BaseModel):
    """Structured liveness response returned by GET /health."""

    status: Literal["ok"] = "ok"
    service: str


class ReadinessResponse(BaseModel):
    """Structured readiness response returned by GET /ready."""

    status: Literal["ready", "not_ready"]
    qdrant_connected: bool
    embedding_ready: bool
    collection_name: str
    indexed_count: int = Field(ge=0)
    message: str


class KnowledgeRecord(BaseModel):
    """Validated customer-support knowledge base entry."""

    model_config = ConfigDict(str_strip_whitespace=True)

    id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    source: str = Field(..., min_length=1)


class IngestionReport(BaseModel):
    """Structured summary produced by knowledge-base ingestion."""

    total_records: int = Field(ge=0)
    indexed_points: int = Field(ge=0)
    skipped_records: int = Field(ge=0)
    errors: list[str] = Field(default_factory=list)


class KnowledgeStatsResponse(BaseModel):
    """Current knowledge-base and vector index metadata returned by GET /api/knowledge/stats."""

    collection_name: str
    indexed_count: int = Field(ge=0)
    embedding_model: str
    qdrant_mode: Literal["local", "cloud"]
    ready: bool


class RetrievedChunk(BaseModel):
    """Single retrieved vector hit from Qdrant with raw cosine similarity score."""

    point_id: str
    doc_id: str
    title: str
    category: str
    source: str
    content: str
    score: float
    chunk_index: int = Field(default=0, ge=0)


class RetryInfo(BaseModel):
    """Metadata describing bounded query refinement and retry execution."""

    attempted: bool = False
    improved: bool = False
    attempts: int = Field(default=1, ge=1, le=2)
    rewritten_query: str | None = None
    initial_top_score: float | None = None
    final_top_score: float | None = None


class RetrievalResult(BaseModel):
    """Complete result from RetrievalService including classification and retry info."""

    status: Literal["grounded", "weak", "abstained"]
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    retry: RetryInfo


class ChatRequest(BaseModel):
    """User question payload accepted by POST /api/chat."""

    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(..., min_length=1, max_length=2000)
    conversation_id: str | None = Field(default=None, max_length=128)

    @field_validator("conversation_id", mode="before")
    @classmethod
    def _blank_conversation_id_to_none(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped if stripped else None
        return value


class ChatSource(BaseModel):
    """Citation metadata linking an answer claim back to a retrieved KB record."""

    citation_id: int = Field(..., ge=1)
    doc_id: str
    title: str
    category: str
    source: str
    snippet: str
    score: float


class ChatResponse(BaseModel):
    """Structured answer response returned by POST /api/chat."""

    answer: str
    retrieval_status: Literal["grounded", "weak", "abstained"]
    sources: list[ChatSource] = Field(default_factory=list)
    retry: RetryInfo
    engine: Literal["ollama", "extractive_fallback", "abstention"]
    conversation_id: str
    fallback_used: bool = False


class ErrorDetail(BaseModel):
    """Sanitized validation error detail for a single request field."""

    field: str
    message: str


class ErrorBody(BaseModel):
    """Inner error body returned by centralized exception handlers."""

    code: str
    message: str
    details: list[ErrorDetail] | None = None


class ErrorResponse(BaseModel):
    """Consistent top-level JSON error envelope."""

    error: ErrorBody
