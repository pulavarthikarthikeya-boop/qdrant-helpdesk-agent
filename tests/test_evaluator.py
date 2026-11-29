"""Focused offline tests for HiDevs evaluator integration and agent_config.yaml."""

import importlib
from pathlib import Path

import pytest
import yaml
from qdrant_client import QdrantClient

from app.core.config import PROJECT_ROOT, Settings
from app.core.errors import RetrievalBackendError
from app.evaluator.helpdesk_agent import HelpdeskEvaluatorAgent
from app.evaluator.tools import parse_notes_to_records, qdrant_search, qdrant_upsert
from app.services.qdrant_service import QdrantService
from tests.conftest import FakeEmbeddingService


def _resolve_symbol(dotted_spec: str) -> object:
    module_path, attr_name = dotted_spec.split(":", 1)
    module = importlib.import_module(module_path)
    return getattr(module, attr_name)


def test_agent_config_yaml_matches_required_schema_and_imports() -> None:
    """Verify agent_config.yaml uses valid HiDevs schema and resolves real project symbols."""
    config_path = Path(PROJECT_ROOT) / "agent_config.yaml"
    assert config_path.is_file()

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert cfg["ps_id"] == "qdrant-helpdesk-agent"

    entry_cfg = cfg["entry"]
    assert entry_cfg["type"] == "python"
    assert entry_cfg["arguments"] == {"docs.notes": "notes", "question.text": "text"}
    entry_cls = _resolve_symbol(entry_cfg["class"])
    assert hasattr(entry_cls, entry_cfg["method"])

    assert set(cfg["input"]["mapping"].keys()) == {"docs.notes", "question.text"}
    assert set(cfg["output"]["mapping"].keys()) == {
        "report.text",
        "answer.source",
        "run.status",
    }
    assert cfg["output"]["tool_trace"] == "$.trajectory"
    assert set(cfg["output"]["schema"]["properties"]["status"]["enum"]) == {
        "complete",
        "failed",
    }
    assert cfg["normalizers"]["run.status"]["values"] == {
        "complete": "complete",
        "failed": "failed",
    }

    tools_by_cap = {tool["capability"]: tool for tool in cfg["tools"]}
    assert set(tools_by_cap.keys()) == {"qdrant.upsert", "qdrant.search"}
    for tool_cfg in tools_by_cap.values():
        fn = _resolve_symbol(tool_cfg["function"])
        assert callable(fn)

    assert cfg["requirements"]["vector_store"]["name"] == "qdrant"
    assert cfg["requirements"]["vector_store"]["import"] == "qdrant_client"
    assert (
        cfg["requirements"]["vector_store"]["call"]
        == "qdrant_client.QdrantClient.query_points"
    )

    llm_cfg = cfg["requirements"]["llm"]
    assert set(llm_cfg.keys()) == {"provider", "model", "import", "call"}
    assert llm_cfg["provider"] == "other"
    assert llm_cfg["model"] == "llama3.2"
    assert llm_cfg["import"] == "httpx"
    assert llm_cfg["call"] == "app.services.answer_service.call_ollama_generate"
    llm_mod, llm_fn = llm_cfg["call"].rsplit(".", 1)
    assert callable(getattr(importlib.import_module(llm_mod), llm_fn))


def test_parse_notes_and_standalone_qdrant_tools() -> None:
    """Verify standalone qdrant_upsert and qdrant_search work end-to-end in memory."""
    notes = (
        "# Password Reset\n"
        "Customers can reset their password from the login page using Forgot Password.\n\n"
        "# Shipping Policy\n"
        "Standard ground shipping delivers within 3 to 5 business days."
    )
    records = parse_notes_to_records(notes)
    assert len(records) == 2
    assert records[0].title == "Password Reset"

    mem_qdrant = QdrantService(
        mode="local",
        collection_name="standalone_tool_test",
        client=QdrantClient(":memory:"),
    )
    fake_embed = FakeEmbeddingService()
    settings = Settings(_env_file=None)

    try:
        upsert_summary = qdrant_upsert(
            notes,
            qdrant_service=mem_qdrant,
            embedding_service=fake_embed,
            settings=settings,
        )
        assert upsert_summary["records_parsed"] == 2
        assert upsert_summary["points_upserted"] == 2

        hits = qdrant_search(
            "How do I reset my password?",
            limit=2,
            qdrant_service=mem_qdrant,
            embedding_service=fake_embed,
            settings=settings,
        )
        assert len(hits) >= 1
        assert hits[0]["title"] == "Password Reset"
    finally:
        mem_qdrant.close()


def test_evaluator_agent_grounded_answer_and_real_tool_trace() -> None:
    """Verify evaluator agent ingests docs.notes, searches Qdrant, and returns all fields."""
    agent = HelpdeskEvaluatorAgent(
        settings=Settings(_env_file=None),
        embedding_service=FakeEmbeddingService(),
    )
    notes = (
        "# Password Reset Policy\n"
        "Select Forgot Password on the login screen to receive a reset link within two minutes.\n\n"
        "# Billing Cycle\n"
        "Monthly subscriptions renew on the same calendar day as initial signup."
    )

    result = agent.run(notes=notes, text="How do I reset my password?")

    assert result["status"] == "complete"
    assert "Forgot Password" in result["answer"]
    assert "Password Reset Policy" in result["source"]
    assert [step["name"] for step in result["trajectory"]] == [
        "qdrant.upsert",
        "qdrant.search",
    ]
    assert result["trajectory"][0]["points_upserted"] == 2
    assert result["trajectory"][1]["attempt"] == 1
    assert result["trajectory"][1]["hits"] >= 1


def test_evaluator_agent_weak_query_triggers_retry_and_traces_both_searches() -> None:
    """Verify weak queries run bounded retry and record both real Qdrant searches."""
    agent = HelpdeskEvaluatorAgent(
        settings=Settings(_env_file=None),
        embedding_service=FakeEmbeddingService(),
    )
    notes = (
        "# Shipping Information\n"
        "Standard ground shipping delivers in 3 to 5 business days with email tracking."
    )

    result = agent.run(
        notes=notes,
        text=(
            "Hi there sorry please could you actually tell me wondering "
            "if anyone knows about shipping?"
        ),
    )

    assert result["status"] == "complete"
    assert "Shipping Information" in result["source"]
    assert [step["name"] for step in result["trajectory"]] == [
        "qdrant.upsert",
        "qdrant.search",
        "qdrant.search",
    ]
    assert result["trajectory"][1]["attempt"] == 1
    assert result["trajectory"][2]["attempt"] == 2


def test_evaluator_agent_abstains_honestly_with_empty_source() -> None:
    """Verify unsupported questions abstain cleanly with empty answer.source."""
    agent = HelpdeskEvaluatorAgent(
        settings=Settings(_env_file=None),
        embedding_service=FakeEmbeddingService(),
    )
    notes = (
        "# Password Reset\n"
        "Customers can reset their password from the login screen."
    )

    result = agent.run(
        notes=notes,
        text="What is the recipe for chocolate lava cake?",
    )

    assert result["status"] == "complete"
    assert result["source"] == ""
    assert "could not find enough reliable support documentation" in result["answer"].lower()
    assert result["trajectory"][0]["name"] == "qdrant.upsert"
    assert any(step["name"] == "qdrant.search" for step in result["trajectory"])


def test_evaluator_agent_isolates_notes_across_runs() -> None:
    """Verify sequential benchmark cases use isolated collections without cross-case leakage."""
    agent = HelpdeskEvaluatorAgent(
        settings=Settings(_env_file=None),
        embedding_service=FakeEmbeddingService(),
    )

    case_1 = agent.run(
        notes="# Refund Policy\nMonthly plans qualify for refunds within 14 calendar days.",
        text="How many days do refunds take?",
    )
    assert case_1["status"] == "complete"
    assert "Refund Policy" in case_1["source"]

    case_2 = agent.run(
        notes="# Shipping Information\nStandard shipping delivers in 3 to 5 business days.",
        text="How many days do refunds take?",
    )
    assert case_2["status"] == "complete"
    assert case_2["source"] == ""


def test_evaluator_agent_errors_return_required_empty_fields_and_failed_status() -> None:
    """Verify invalid input and backend errors return empty outputs, failed status, and real trace."""
    agent = HelpdeskEvaluatorAgent(
        settings=Settings(_env_file=None),
        embedding_service=FakeEmbeddingService(),
    )

    empty_notes_res = agent.run(notes="   ", text="How do I reset my password?")
    assert empty_notes_res == {
        "answer": "",
        "source": "",
        "status": "failed",
        "trajectory": [],
    }

    empty_question_res = agent.run(notes="Reset passwords via login screen.", text="  ")
    assert empty_question_res == {
        "answer": "",
        "source": "",
        "status": "failed",
        "trajectory": [],
    }

    def failing_search_factory(collection_name: str) -> QdrantService:
        svc = QdrantService(
            mode="local",
            collection_name=collection_name,
            client=QdrantClient(":memory:"),
        )
        svc.search = lambda **kwargs: (_ for _ in ()).throw(  # type: ignore[method-assign]
            RetrievalBackendError("simulated search failure")
        )
        return svc

    failing_agent = HelpdeskEvaluatorAgent(
        settings=Settings(_env_file=None),
        embedding_service=FakeEmbeddingService(),
        qdrant_service_factory=failing_search_factory,
    )
    search_err_res = failing_agent.run(
        notes="# Password Reset\nUse Forgot Password on login.",
        text="How do I reset my password?",
    )
    assert search_err_res["status"] == "failed"
    assert search_err_res["answer"] == ""
    assert search_err_res["source"] == ""
    # Upsert succeeded before search failed; failed search must NOT be fabricated.
    assert [step["name"] for step in search_err_res["trajectory"]] == ["qdrant.upsert"]
