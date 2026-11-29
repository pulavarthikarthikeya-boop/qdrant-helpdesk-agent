"""Semantic retrieval service with weak-result detection and bounded query retry."""

from collections.abc import Callable
import re
from typing import Literal

from app.models.schemas import RetrievalResult, RetrievedChunk, RetryInfo
from app.services.embedding_service import EmbeddingService
from app.services.qdrant_service import QdrantService

_STATUS_RANK: dict[Literal["abstained", "weak", "grounded"], int] = {
    "abstained": 0,
    "weak": 1,
    "grounded": 2,
}

_CONVERSATIONAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "actually",
        "am",
        "an",
        "and",
        "any",
        "anyone",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "for",
        "from",
        "get",
        "give",
        "got",
        "have",
        "hello",
        "help",
        "hey",
        "hi",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "know",
        "let",
        "like",
        "may",
        "me",
        "might",
        "my",
        "need",
        "of",
        "on",
        "or",
        "our",
        "please",
        "really",
        "so",
        "some",
        "someone",
        "sorry",
        "tell",
        "thank",
        "thanks",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "to",
        "trying",
        "want",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "wondering",
        "would",
        "you",
        "your",
    }
)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*", re.IGNORECASE)

_INTENT_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "undo": ("cancel", "cancellation"),
    "mistake": ("cancel",),
    "reimburse": ("refund",),
    "reimbursement": ("refund",),
    "locked": ("password", "reset"),
    "signin": ("login", "password"),
    "bill": ("billing", "invoice"),
    "receipt": ("invoice",),
    "arrive": ("delivery", "shipping"),
    "parcel": ("shipping", "delivery"),
}


def simplify_query(query: str) -> str:
    """Deterministically extract core keywords from conversational/noisy user queries."""
    tokens = _TOKEN_PATTERN.findall(query.lower())
    keywords: list[str] = []
    seen: set[str] = set()

    for token in tokens:
        if token in _CONVERSATIONAL_STOPWORDS:
            continue
        if len(token) == 1 and not token.isdigit():
            continue
        if token not in seen:
            seen.add(token)
            keywords.append(token)

    return " ".join(keywords)


def refine_query(query: str) -> str:
    """Simplify noisy queries and add concise domain-intent terms for retry search."""
    simplified = simplify_query(query)
    if not simplified:
        return ""

    tokens = simplified.split()
    seen = set(tokens)
    for token in list(tokens):
        for expansion in _INTENT_EXPANSIONS.get(token, ()):
            if expansion not in seen:
                seen.add(expansion)
                tokens.append(expansion)
                if len(tokens) >= 8:
                    return " ".join(tokens)

    return " ".join(tokens)


def _normalize_tokens(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(text.lower())


class RetrievalService:
    """Searches Qdrant and performs a bounded query-rewrite retry when results are weak."""

    def __init__(
        self,
        *,
        embedding_service: EmbeddingService,
        qdrant_service: QdrantService,
        top_k: int = 5,
        relevance_threshold: float = 0.70,
        weak_threshold: float = 0.58,
        max_attempts: int = 2,
        search_text_fn: Callable[[str, int], list[RetrievedChunk]] | None = None,
    ) -> None:
        if weak_threshold >= relevance_threshold:
            raise ValueError("weak_threshold must be strictly less than relevance_threshold.")
        self.embedding_service = embedding_service
        self.qdrant_service = qdrant_service
        self.top_k = top_k
        self.relevance_threshold = relevance_threshold
        self.weak_threshold = weak_threshold
        # Hard cap at 2 total attempts to prevent unbounded retry loops.
        self.max_attempts = min(max(1, max_attempts), 2)
        self._search_text_fn = search_text_fn

    def _classify(
        self,
        chunks: list[RetrievedChunk],
    ) -> tuple[Literal["grounded", "weak", "abstained"], float | None]:
        if not chunks:
            return "abstained", None

        top_score = float(chunks[0].score)
        if top_score >= self.relevance_threshold:
            return "grounded", top_score
        if top_score >= self.weak_threshold:
            return "weak", top_score
        return "abstained", top_score

    def _run_search(
        self,
        query_text: str,
    ) -> tuple[list[RetrievedChunk], Literal["grounded", "weak", "abstained"], float | None]:
        if self._search_text_fn is not None:
            chunks = self._search_text_fn(query_text, self.top_k)
        else:
            vector = self.embedding_service.embed_query(query_text)
            chunks = self.qdrant_service.search(query_vector=vector, limit=self.top_k)
        chunks.sort(key=lambda item: item.score, reverse=True)
        status, top_score = self._classify(chunks)
        return chunks, status, top_score

    def retrieve(self, question: str) -> RetrievalResult:
        """Run initial Qdrant search and retry at most once if initial evidence is weak."""
        chunks_1, status_1, score_1 = self._run_search(question)

        if status_1 == "grounded" or self.max_attempts < 2:
            return RetrievalResult(
                status=status_1,
                chunks=chunks_1,
                retry=RetryInfo(
                    attempted=False,
                    improved=False,
                    attempts=1,
                    rewritten_query=None,
                    initial_top_score=score_1,
                    final_top_score=score_1,
                ),
            )

        rewritten = refine_query(question)
        if not rewritten or _normalize_tokens(rewritten) == _normalize_tokens(question):
            return RetrievalResult(
                status=status_1,
                chunks=chunks_1,
                retry=RetryInfo(
                    attempted=False,
                    improved=False,
                    attempts=1,
                    rewritten_query=None,
                    initial_top_score=score_1,
                    final_top_score=score_1,
                ),
            )

        chunks_2, status_2, score_2 = self._run_search(rewritten)

        status_upgraded = _STATUS_RANK[status_2] > _STATUS_RANK[status_1]
        score_improved = (
            score_2 is not None
            and (score_1 is None or score_2 > score_1 + 1e-6)
        )
        improved = status_upgraded or score_improved

        if improved:
            final_status = status_2
            final_chunks = chunks_2
            final_score = score_2
        else:
            final_status = status_1
            final_chunks = chunks_1
            final_score = score_1

        return RetrievalResult(
            status=final_status,
            chunks=final_chunks,
            retry=RetryInfo(
                attempted=True,
                improved=improved,
                attempts=2,
                rewritten_query=rewritten,
                initial_top_score=score_1,
                final_top_score=final_score,
            ),
        )
