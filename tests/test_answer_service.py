"""Tests for AnswerService extractive grounding, weak qualification, abstention, and Ollama."""

import httpx

from app.models.schemas import RetrievalResult, RetrievedChunk, RetryInfo
from app.services.answer_service import AnswerService


def _chunk(doc_id: str, title: str, content: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        point_id=f"pt-{doc_id}",
        doc_id=doc_id,
        title=title,
        category="billing",
        source=f"synthetic-demo-kb/{doc_id}",
        content=content,
        score=score,
    )


def test_answer_service_grounded_extractive_citations() -> None:
    """Verify grounded retrieval returns cited extractive answers and matching sources."""
    retrieval = RetrievalResult(
        status="grounded",
        chunks=[
            _chunk(
                "kb-004",
                "Refund Eligibility and Processing Procedures",
                (
                    "Synthetic Demo Policy: Monthly plans are eligible for a full refund within "
                    "14 calendar days of the initial charge. Approved refunds appear within 5 to 7 business days."
                ),
                0.84,
            )
        ],
        retry=RetryInfo(attempted=False, improved=False, attempts=1, initial_top_score=0.84, final_top_score=0.84),
    )

    service = AnswerService(weak_threshold=0.58, ollama_enabled=False)
    response = service.generate_answer(question="How many days for a monthly plan refund?", retrieval=retrieval)

    assert response.retrieval_status == "grounded"
    assert response.engine == "extractive_fallback"
    assert response.fallback_used is False
    assert len(response.sources) == 1
    assert response.sources[0].citation_id == 1
    assert "[1]" in response.answer
    assert "14 calendar days" in response.answer


def test_answer_service_weak_qualifies_partial_evidence() -> None:
    """Verify weak evidence includes explicit partial-evidence qualification."""
    retrieval = RetrievalResult(
        status="weak",
        chunks=[
            _chunk(
                "kb-003",
                "Monthly Billing Dates",
                "Subscriptions renew automatically on the same calendar day each month.",
                0.61,
            )
        ],
        retry=RetryInfo(attempted=True, improved=False, attempts=2, rewritten_query="billing dates"),
    )

    service = AnswerService(weak_threshold=0.58)
    response = service.generate_answer(question="Can I pay quarterly in euros?", retrieval=retrieval)

    assert response.retrieval_status == "weak"
    assert "partial" in response.answer.lower()
    assert len(response.sources) == 1


def test_answer_service_abstains_without_calling_ollama() -> None:
    """Verify abstained retrieval never calls Ollama and returns empty sources."""
    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"response": "Should never run"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    retrieval = RetrievalResult(
        status="abstained",
        chunks=[],
        retry=RetryInfo(attempted=True, improved=False, attempts=2, rewritten_query="lava cake"),
    )

    service = AnswerService(ollama_enabled=True, http_client=client)
    response = service.generate_answer(question="Recipe for lava cake?", retrieval=retrieval)
    client.close()

    assert called is False
    assert response.retrieval_status == "abstained"
    assert response.engine == "abstention"
    assert response.sources == []
    assert "support notes" in response.answer.lower()
    assert "knowledge_base.json" not in response.answer
    assert "re-ingestion" not in response.answer.lower()
    assert "similarity threshold" not in response.answer.lower()


def test_answer_service_excludes_unrelated_lower_scoring_chunks() -> None:
    """Verify secondary chunks outside the score margin are excluded from answers and sources."""
    retrieval = RetrievalResult(
        status="grounded",
        chunks=[
            _chunk(
                "d2",
                "d2",
                "Orders can be cancelled until they are shipped, from the My Orders page.",
                0.79,
            ),
            _chunk(
                "d1",
                "d1",
                "Free shipping applies to orders above 999 rupees.",
                0.62,
            ),
            _chunk(
                "d3",
                "d3",
                "Returns are accepted within 7 days if the item is unused.",
                0.60,
            ),
        ],
        retry=RetryInfo(attempted=False, improved=False, attempts=1, initial_top_score=0.79, final_top_score=0.79),
    )

    service = AnswerService(weak_threshold=0.58, ollama_enabled=False)
    response = service.generate_answer(
        question="Can an order placed by mistake be undone?",
        retrieval=retrieval,
    )

    assert response.retrieval_status == "grounded"
    assert [src.doc_id for src in response.sources] == ["d2"]
    assert "Orders can be cancelled until they are shipped" in response.answer
    assert "Free shipping" not in response.answer
    assert "Returns are accepted" not in response.answer
    assert "weak retrieval evidence" not in response.answer.lower()


def test_answer_service_ollama_success_and_failure_fallback() -> None:
    """Verify mocked Ollama succeeds when healthy and falls back cleanly on HTTP errors."""
    retrieval = RetrievalResult(
        status="grounded",
        chunks=[
            _chunk(
                "kb-001",
                "How to Reset Your Account Password",
                "Select Forgot Password and use the single-use reset link within 30 minutes.",
                0.88,
            )
        ],
        retry=RetryInfo(attempted=False, improved=False, attempts=1),
    )

    ok_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={"response": "Select Forgot Password to get a 30-minute reset link [1]."},
            )
        )
    )
    ok_service = AnswerService(ollama_enabled=True, http_client=ok_client)
    ok_resp = ok_service.generate_answer(question="Reset password?", retrieval=retrieval)
    ok_client.close()

    assert ok_resp.engine == "ollama"
    assert ok_resp.fallback_used is False
    assert "[1]" in ok_resp.answer

    err_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(503, json={"error": "ollama offline"})
        )
    )
    fallback_service = AnswerService(ollama_enabled=True, http_client=err_client)
    fb_resp = fallback_service.generate_answer(question="Reset password?", retrieval=retrieval)
    err_client.close()

    assert fb_resp.engine == "extractive_fallback"
    assert fb_resp.fallback_used is True
    assert "30 minutes" in fb_resp.answer
