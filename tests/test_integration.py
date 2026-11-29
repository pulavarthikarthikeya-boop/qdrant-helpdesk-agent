"""Connected system integration tests using in-memory Qdrant and fake embeddings."""

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.errors import RetrievalBackendError
from app.main import create_app
from tests.conftest import FakeEmbeddingService, build_in_memory_qdrant_service


def _build_test_app(*, qdrant_service=None, embedding_service=None):
    settings = Settings(_env_file=None, environment="testing")
    return create_app(
        settings=settings,
        qdrant_service=qdrant_service or build_in_memory_qdrant_service("integration_notes"),
        embedding_service=embedding_service or FakeEmbeddingService(settings.embedding_model),
    )


def test_full_end_to_end_rag_chat_reingest_and_frontend() -> None:
    """Verify startup ingestion, stats, grounded chat, weak+retry, abstention, and UI."""
    app = _build_test_app()

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

        ready_res = client.get("/ready")
        assert ready_res.status_code == 200
        ready_json = ready_res.json()
        assert ready_json["status"] == "ready"
        assert ready_json["qdrant_connected"] is True
        assert ready_json["embedding_ready"] is True
        assert ready_json["indexed_count"] == 8

        stats_res = client.get("/api/knowledge/stats")
        assert stats_res.status_code == 200
        assert stats_res.json()["indexed_count"] == 8
        assert stats_res.json()["ready"] is True

        # Idempotent reingest must keep indexed_count at 8.
        reingest_res = client.post("/api/knowledge/reingest")
        assert reingest_res.status_code == 200
        assert reingest_res.json()["indexed_points"] == 8
        assert client.get("/api/knowledge/stats").json()["indexed_count"] == 8

        # 1. Grounded question
        grounded_res = client.post(
            "/api/chat",
            json={"question": "How do I reset my account password?"},
        )
        assert grounded_res.status_code == 200
        grounded_data = grounded_res.json()
        assert grounded_data["retrieval_status"] == "grounded"
        assert grounded_data["engine"] == "extractive_fallback"
        assert len(grounded_data["sources"]) >= 1
        assert grounded_data["sources"][0]["doc_id"] == "kb-001"
        assert grounded_data["retry"]["attempted"] is False

        # 2. Conversational noisy question triggers bounded retry and improves retrieval
        retry_res = client.post(
            "/api/chat",
            json={
                "question": (
                    "Hi there sorry please could you actually tell me wondering "
                    "if anyone knows about shipping?"
                )
            },
        )
        assert retry_res.status_code == 200
        retry_data = retry_res.json()
        assert retry_data["retry"]["attempted"] is True
        assert retry_data["retry"]["improved"] is True
        assert retry_data["retry"]["attempts"] == 2
        assert retry_data["retry"]["rewritten_query"] == "knows shipping"
        assert retry_data["retrieval_status"] == "grounded"
        assert retry_data["sources"][0]["doc_id"] == "kb-005"

        # 3. Out-of-scope question abstains honestly
        abstain_res = client.post(
            "/api/chat",
            json={"question": "What is the recipe for chocolate lava cake?"},
        )
        assert abstain_res.status_code == 200
        abstain_data = abstain_res.json()
        assert abstain_data["retrieval_status"] == "abstained"
        assert abstain_data["engine"] == "abstention"
        assert abstain_data["sources"] == []

        # 4. Browser UI and static assets
        ui_res = client.get("/")
        assert ui_res.status_code == 200
        assert "Qdrant Help-desk Agent" in ui_res.text

        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200


def test_startup_failure_marks_app_unready_and_returns_503() -> None:
    """Verify failed startup keeps /ready and /api/chat returning safe 503 payloads."""

    class BrokenEmbeddingService(FakeEmbeddingService):
        def initialize(self) -> None:
            raise RuntimeError("simulated fastembed outage")

    app = _build_test_app(embedding_service=BrokenEmbeddingService())

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

        ready_res = client.get("/ready")
        assert ready_res.status_code == 503
        assert ready_res.json()["status"] == "not_ready"

        chat_res = client.post("/api/chat", json={"question": "Reset password?"})
        assert chat_res.status_code == 503
        assert chat_res.json()["error"]["code"] == "service_not_ready"

        reingest_res = client.post("/api/knowledge/reingest")
        assert reingest_res.status_code == 503
        assert reingest_res.json()["error"]["code"] == "service_not_ready"


def test_runtime_qdrant_failure_returns_503_never_fabricated_answer(monkeypatch) -> None:
    """Verify runtime vector search failure propagates safe 503 JSON error."""
    qdrant = build_in_memory_qdrant_service("runtime_err")
    app = _build_test_app(qdrant_service=qdrant)

    with TestClient(app) as client:
        monkeypatch.setattr(
            qdrant,
            "search",
            lambda **kwargs: (_ for _ in ()).throw(
                RetrievalBackendError("Vector database connection failed.")
            ),
        )

        res = client.post("/api/chat", json={"question": "How do I reset my password?"})
        assert res.status_code == 503
        body = res.json()
        assert body["error"]["code"] == "service_unavailable"
        assert "answer" not in body


def test_centralized_error_handlers_and_no_leakage() -> None:
    """Verify 404, 405, 422, and 500 responses use consistent JSON without leaking internals."""
    app = _build_test_app()

    @app.get("/_test_boom")
    def boom_route() -> None:
        raise RuntimeError(
            "Traceback secret-api-key=leak C:\\Users\\Pkart\\sensitive\\path.py"
        )

    with TestClient(app, raise_server_exceptions=False) as client:
        # 404 unknown route
        res_404 = client.get("/does-not-exist")
        assert res_404.status_code == 404
        assert res_404.json() == {
            "error": {
                "code": "not_found",
                "message": "The requested resource was not found.",
            }
        }

        # 405 wrong method
        res_405 = client.get("/api/chat")
        assert res_405.status_code == 405
        assert res_405.json()["error"]["code"] == "method_not_allowed"

        # 422 empty whitespace question
        res_422_empty = client.post("/api/chat", json={"question": "   "})
        assert res_422_empty.status_code == 422
        assert res_422_empty.json()["error"]["code"] == "validation_error"
        assert len(res_422_empty.json()["error"]["details"]) >= 1

        # 422 oversized question
        res_422_long = client.post("/api/chat", json={"question": "x" * 2001})
        assert res_422_long.status_code == 422
        assert res_422_long.json()["error"]["code"] == "validation_error"

        # 422 malformed JSON body
        res_422_bad_json = client.post(
            "/api/chat",
            content="{not-valid-json",
            headers={"Content-Type": "application/json"},
        )
        assert res_422_bad_json.status_code == 422
        assert res_422_bad_json.json()["error"]["code"] == "validation_error"

        # 500 unexpected exception masks traceback, secret, and filesystem path
        res_500 = client.get("/_test_boom")
        assert res_500.status_code == 500
        body_500 = res_500.json()
        assert body_500 == {
            "error": {
                "code": "internal_server_error",
                "message": "An unexpected internal error occurred. Please try again later.",
            }
        }
        serialized = res_500.text
        assert "Traceback" not in serialized
        assert "secret-api-key" not in serialized
        assert "Pkart" not in serialized
