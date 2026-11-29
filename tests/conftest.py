"""Shared offline fixtures and deterministic test doubles for unit & integration tests."""

import hashlib
import math
import re
from typing import Any

from qdrant_client import QdrantClient

from app.services.embedding_service import EmbeddingService
from app.services.qdrant_service import QdrantService

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*", re.IGNORECASE)

_TOPIC_CLUSTERS: tuple[frozenset[str], ...] = (
    frozenset({"password", "reset", "forgot", "login", "spam"}),
    frozenset({"email", "address", "profile", "verify", "verification"}),
    frozenset({"billing", "invoice", "invoices", "monthly", "renew", "renewal", "charge"}),
    frozenset({"refund", "refunds", "return", "returned", "eligibility", "bank"}),
    frozenset({"shipping", "ship", "dispatch", "delivery", "tracking", "carrier", "warehouse"}),
    frozenset({"support", "contact", "hours", "utc", "chat", "weekend", "triage"}),
    frozenset({"two-factor", "authenticator", "recovery", "lockout", "codes"}),
    frozenset(
        {
            "cancel",
            "canceling",
            "cancelled",
            "cancellation",
            "downgrade",
            "downgrading",
            "subscription",
            "deleting",
            "undo",
            "mistake",
        }
    ),
)

_FILLER_NOISE_WORDS: frozenset[str] = frozenset(
    {
        "hi",
        "hello",
        "hey",
        "there",
        "sorry",
        "please",
        "wondering",
        "actually",
        "anyone",
        "tell",
        "could",
    }
)


class FakeTextEmbeddingModel:
    """Offline FastEmbed-compatible fake producing deterministic 64-dim unit vectors."""

    embedding_size = 64

    @staticmethod
    def _embed_one(text: str) -> list[float]:
        vec = [0.0] * 64
        tokens = _TOKEN_RE.findall(text.lower())
        base_token_weight = 0.25 / math.sqrt(max(1, len(tokens)))

        # Topic subspace [0..7] scales with topic hits; conversational filler dilutes norm.
        for cluster_idx, keywords in enumerate(_TOPIC_CLUSTERS):
            hits = sum(1 for tok in tokens if tok in keywords)
            if hits > 0:
                vec[cluster_idx] += 1.5 * hits

        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            bucket = 8 + (int.from_bytes(digest, "big") % 56)
            weight = 0.55 if tok in _FILLER_NOISE_WORDS else base_token_weight
            vec[bucket] += weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[8] = 1.0
            return vec
        return [v / norm for v in vec]

    def passage_embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def query_embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]


class FakeEmbeddingService(EmbeddingService):
    """Offline EmbeddingService backed by FakeTextEmbeddingModel (zero downloads)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        super().__init__(model_name=model_name, model=FakeTextEmbeddingModel())


def build_in_memory_qdrant_service(collection_name: str = "helpdesk_notes") -> QdrantService:
    """Return an in-memory QdrantService that never touches .qdrant_storage on disk."""
    return QdrantService(
        mode="local",
        collection_name=collection_name,
        client=QdrantClient(":memory:"),
    )


def patch_in_memory_backends(
    monkeypatch: Any,
    collection_name: str = "helpdesk_notes",
) -> dict[str, Any]:
    """Patch app.main factory functions to use in-memory Qdrant and fake embeddings."""
    holder: dict[str, Any] = {}

    def _fake_qdrant_factory(settings: Any) -> QdrantService:
        svc = build_in_memory_qdrant_service(collection_name=settings.qdrant_collection_name)
        holder["qdrant"] = svc
        return svc

    def _fake_embedding_factory(settings: Any) -> EmbeddingService:
        svc = FakeEmbeddingService(model_name=settings.embedding_model)
        holder["embedding"] = svc
        return svc

    monkeypatch.setattr("app.main.build_qdrant_service", _fake_qdrant_factory)
    monkeypatch.setattr("app.main.build_embedding_service", _fake_embedding_factory)
    return holder
