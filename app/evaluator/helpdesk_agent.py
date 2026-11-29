"""HiDevs evaluator entry agent wiring docs.notes ingestion and Qdrant RAG."""

from collections.abc import Callable
import logging
from typing import Any
from uuid import uuid4

import qdrant_client

from app.core.config import Settings, get_settings
from app.evaluator.tools import get_shared_embedding_service, qdrant_search, qdrant_upsert
from app.models.schemas import RetrievedChunk
from app.services.answer_service import AnswerService
from app.services.embedding_service import EmbeddingService
from app.services.qdrant_service import QdrantService
from app.services.retrieval_service import RetrievalService

logger = logging.getLogger(__name__)


class HelpdeskEvaluatorAgent:
    """HiDevs evaluator entry class integrating Qdrant upsert, retrieval, retry, and answering."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        embedding_service: EmbeddingService | None = None,
        qdrant_service_factory: Callable[[str], QdrantService] | None = None,
        answer_service: AnswerService | None = None,
    ) -> None:
        self._settings = settings
        self._embedding_service = embedding_service
        self._qdrant_service_factory = qdrant_service_factory
        self._answer_service = answer_service

    def _build_run_qdrant_service(self, collection_name: str) -> QdrantService:
        if self._qdrant_service_factory is not None:
            return self._qdrant_service_factory(collection_name)
        return QdrantService(
            mode="local",
            collection_name=collection_name,
            client=qdrant_client.QdrantClient(":memory:"),
        )

    def run(
        self,
        notes: str | list[Any] | None = None,
        text: str | None = None,
    ) -> dict[str, Any]:
        """Run end-to-end ingestion, semantic retrieval + retry, and grounded answer generation."""
        trajectory: list[dict[str, Any]] = []

        has_valid_notes = (
            isinstance(notes, str) and bool(notes.strip())
        ) or (
            isinstance(notes, list) and len(notes) > 0
        )
        has_valid_question = isinstance(text, str) and bool(text.strip())

        if not has_valid_notes or not has_valid_question:
            return {
                "answer": "",
                "source": "",
                "status": "failed",
                "trajectory": trajectory,
            }

        assert text is not None
        cleaned_question = text.strip()
        active_settings = self._settings or get_settings()
        active_embedding = self._embedding_service or get_shared_embedding_service(
            active_settings
        )
        active_answer = self._answer_service or AnswerService(
            weak_threshold=active_settings.retrieval_weak_threshold,
            ollama_enabled=active_settings.ollama_enabled,
            ollama_base_url=active_settings.ollama_base_url,
            ollama_model=active_settings.ollama_model,
            ollama_timeout_seconds=active_settings.ollama_timeout_seconds,
        )

        collection_name = f"eval_{uuid4().hex[:12]}"
        qdrant_svc = self._build_run_qdrant_service(collection_name)
        search_attempts = 0
        primary_threshold = max(
            active_settings.retrieval_weak_threshold,
            round(active_settings.retrieval_relevance_threshold - 0.05, 4),
        )
        retry_threshold = active_settings.retrieval_weak_threshold
        retry_limit = 1

        def _search_and_trace(search_query: str, limit: int) -> list[RetrievedChunk]:
            nonlocal search_attempts
            if search_attempts == 0:
                attempt_threshold = primary_threshold
                attempt_limit = limit
            else:
                attempt_threshold = retry_threshold
                attempt_limit = retry_limit

            raw_hits = qdrant_search(
                query=search_query,
                limit=attempt_limit,
                score_threshold=attempt_threshold,
                qdrant_service=qdrant_svc,
                embedding_service=active_embedding,
                settings=active_settings,
            )
            chunks = [RetrievedChunk.model_validate(item) for item in raw_hits]
            search_attempts += 1
            top_score = round(float(chunks[0].score), 4) if chunks else None
            trajectory.append(
                {
                    "name": "qdrant.search",
                    "collection": qdrant_svc.collection_name,
                    "attempt": search_attempts,
                    "hits": len(chunks),
                    "top_score": top_score,
                }
            )
            return chunks

        try:
            upsert_result = qdrant_upsert(
                notes=notes,
                qdrant_service=qdrant_svc,
                embedding_service=active_embedding,
                settings=active_settings,
            )
            trajectory.append(
                {
                    "name": "qdrant.upsert",
                    **upsert_result,
                }
            )

            retrieval_service = RetrievalService(
                embedding_service=active_embedding,
                qdrant_service=qdrant_svc,
                top_k=active_settings.retrieval_top_k,
                relevance_threshold=active_settings.retrieval_relevance_threshold,
                weak_threshold=active_settings.retrieval_weak_threshold,
                max_attempts=active_settings.max_retrieval_attempts,
                search_text_fn=_search_and_trace,
            )
            retrieval_result = retrieval_service.retrieve(cleaned_question)

            chat_response = active_answer.generate_answer(
                question=cleaned_question,
                retrieval=retrieval_result,
            )

            if chat_response.retrieval_status == "abstained" or not chat_response.sources:
                source_text = ""
            else:
                unique_sources: list[str] = []
                for src in chat_response.sources:
                    src_label = src.source.strip()
                    if src_label and src_label not in unique_sources:
                        unique_sources.append(src_label)
                source_text = ", ".join(unique_sources)

            return {
                "answer": chat_response.answer,
                "source": source_text,
                "status": "complete",
                "trajectory": trajectory,
            }
        except Exception:
            logger.exception("HiDevs evaluator run failed")
            return {
                "answer": "",
                "source": "",
                "status": "failed",
                "trajectory": trajectory,
            }
        finally:
            qdrant_svc.close()
