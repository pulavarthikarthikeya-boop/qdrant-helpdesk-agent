"""Tests for RetrievalService classification, query rewriting, and bounded retries."""

from app.models.schemas import RetrievedChunk
from app.services.retrieval_service import RetrievalService, refine_query, simplify_query
from tests.conftest import FakeEmbeddingService


class StubQdrantSearch:
    """Minimal search stub mapping query vectors/calls to deterministic results."""

    def __init__(self, responses: list[list[RetrievedChunk]]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def search(self, query_vector: list[float], limit: int) -> list[RetrievedChunk]:
        self.calls += 1
        if not self._responses:
            return []
        return self._responses.pop(0)


def _make_chunk(doc_id: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        point_id=f"pt-{doc_id}",
        doc_id=doc_id,
        title=f"Title {doc_id}",
        category="support",
        source="demo",
        content="Support details.",
        score=score,
    )


def test_simplify_query_removes_conversational_filler() -> None:
    """Verify deterministic keyword extraction strips conversational noise cleanly."""
    simplified = simplify_query(
        "Hi there! Please can you tell me how do I reset my forgotten password?"
    )
    assert simplified == "reset forgotten password"
    assert simplify_query("Hi, how are you doing?") == ""


def test_retrieval_grounded_skips_retry() -> None:
    """Verify grounded attempt 1 returns immediately with 1 attempt."""
    qdrant = StubQdrantSearch([[_make_chunk("kb-001", 0.85)]])
    service = RetrievalService(
        embedding_service=FakeEmbeddingService(),
        qdrant_service=qdrant,  # type: ignore[arg-type]
        relevance_threshold=0.70,
        weak_threshold=0.58,
        max_attempts=2,
    )

    result = service.retrieve("How do I reset my password?")
    assert result.status == "grounded"
    assert result.retry.attempted is False
    assert result.retry.improved is False
    assert result.retry.attempts == 1
    assert qdrant.calls == 1


def test_retrieval_retries_once_and_adopts_only_when_improved() -> None:
    """Verify retry runs at most once and updates results when score/status improves."""
    qdrant = StubQdrantSearch(
        [
            [_make_chunk("kb-005", 0.62)],
            [_make_chunk("kb-005", 0.81)],
        ]
    )
    service = RetrievalService(
        embedding_service=FakeEmbeddingService(),
        qdrant_service=qdrant,  # type: ignore[arg-type]
    )

    result = service.retrieve("Hi there, please tell me about shipping timelines?")
    assert result.status == "grounded"
    assert result.retry.attempted is True
    assert result.retry.improved is True
    assert result.retry.attempts == 2
    assert result.retry.rewritten_query == "shipping timelines"
    assert result.retry.initial_top_score == 0.62
    assert result.retry.final_top_score == 0.81
    assert qdrant.calls == 2


def test_retrieval_keeps_attempt_1_when_retry_does_not_improve() -> None:
    """Verify worse retry results are rejected in favor of Attempt 1."""
    qdrant = StubQdrantSearch(
        [
            [_make_chunk("kb-003", 0.64)],
            [_make_chunk("kb-003", 0.59)],
        ]
    )
    service = RetrievalService(
        embedding_service=FakeEmbeddingService(),
        qdrant_service=qdrant,  # type: ignore[arg-type]
    )

    result = service.retrieve("Hi please tell me about billing dates")
    assert result.status == "weak"
    assert result.retry.attempted is True
    assert result.retry.improved is False
    assert result.retry.attempts == 2
    assert result.retry.final_top_score == 0.64
    assert qdrant.calls == 2


def test_retrieval_abstains_when_empty_or_below_weak_threshold() -> None:
    """Verify abstention when both attempts return no results or low similarity."""
    qdrant = StubQdrantSearch([[], []])
    service = RetrievalService(
        embedding_service=FakeEmbeddingService(),
        qdrant_service=qdrant,  # type: ignore[arg-type]
    )

    result = service.retrieve("Please tell me chocolate lava cake recipe")
    assert result.status == "abstained"
    assert result.chunks == []
    assert result.retry.attempts == 2
    assert result.retry.improved is False


def test_refine_query_expands_paraphrase_intent_bounded() -> None:
    """Verify refine_query keeps simplify_query intact and expands paraphrase intent."""
    assert simplify_query("I ordered by mistake. Can I undo it?") == "ordered mistake undo"
    refined = refine_query("I ordered by mistake. Can I undo it?")
    assert "cancel" in refined
    assert len(refined.split()) <= 8
