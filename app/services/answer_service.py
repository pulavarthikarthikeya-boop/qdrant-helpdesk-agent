"""Grounded answer synthesis with optional Ollama and deterministic extractive fallback."""

import logging
import re
from uuid import uuid4

import httpx

from app.models.schemas import ChatResponse, ChatSource, RetrievalResult, RetrievedChunk

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_MINOR_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "my",
        "of",
        "on",
        "or",
        "please",
        "the",
        "to",
        "what",
        "when",
        "where",
        "with",
        "you",
        "your",
    }
)


def _trim_snippet(text: str, max_chars: int = 260) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def _clean_policy_prefix(text: str) -> str:
    return re.sub(r"^Synthetic Demo Policy:\s*", "", text.strip(), flags=re.IGNORECASE)


def _extract_query_terms(question: str) -> set[str]:
    return {
        token
        for token in _WORD_RE.findall(question.lower())
        if len(token) > 1 and token not in _MINOR_WORDS
    }


def call_ollama_generate(
    *,
    base_url: str,
    model: str,
    prompt: str,
    timeout_seconds: float,
    http_client: httpx.Client | None = None,
) -> str:
    """Send a grounded generation request to a local Ollama server and return response text."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }
    url = f"{base_url.rstrip('/')}/api/generate"

    if http_client is not None:
        response = http_client.post(
            url,
            json=payload,
            timeout=timeout_seconds,
        )
    else:
        with httpx.Client(timeout=timeout_seconds) as client:
            response = client.post(url, json=payload)

    response.raise_for_status()
    data = response.json()
    return str(data.get("response", "")).strip()


def _select_relevant_sentences(content: str, query_terms: set[str], limit: int = 2) -> str:
    cleaned = _clean_policy_prefix(content)
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    if not sentences:
        return cleaned

    scored: list[tuple[int, int, str]] = []
    for idx, sentence in enumerate(sentences):
        sentence_terms = set(_WORD_RE.findall(sentence.lower()))
        overlap = len(query_terms & sentence_terms)
        scored.append((overlap, -idx, sentence))

    scored.sort(reverse=True)
    if scored[0][0] == 0:
        chosen = sentences[:limit]
    else:
        top_matches = [item for item in scored[:limit] if item[0] > 0]
        # Preserve natural reading order of selected sentences.
        top_matches.sort(key=lambda item: -item[1])
        chosen = [item[2] for item in top_matches]

    return " ".join(chosen)


class AnswerService:
    """Generates cited answers from retrieved Qdrant context or abstains honestly."""

    def __init__(
        self,
        *,
        weak_threshold: float = 0.58,
        ollama_enabled: bool = False,
        ollama_base_url: str = "http://127.0.0.1:11434",
        ollama_model: str = "llama3.2",
        ollama_timeout_seconds: float = 15.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.weak_threshold = weak_threshold
        self.ollama_enabled = ollama_enabled
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.ollama_model = ollama_model
        self.ollama_timeout_seconds = ollama_timeout_seconds
        self._http_client = http_client

    def _build_abstention_answer(self, question: str) -> str:
        cleaned = question.strip().rstrip("?.!")
        if cleaned:
            return (
                f"I couldn't find information about \"{cleaned}\" in the available support notes. "
                "Please contact customer support for confirmation."
            )
        return (
            "I couldn't find information answering your question in the available support notes. "
            "Please contact customer support for confirmation."
        )

    def _select_sources(
        self,
        chunks: list[RetrievedChunk],
        max_sources: int = 3,
        max_score_drop: float = 0.035,
    ) -> tuple[list[RetrievedChunk], list[ChatSource]]:
        eligible = [chunk for chunk in chunks if chunk.score >= self.weak_threshold]
        if not eligible:
            return [], []

        top_score = float(eligible[0].score)
        supporting: list[RetrievedChunk] = []
        seen_docs: set[str] = set()

        for chunk in eligible:
            if supporting and (top_score - float(chunk.score)) > max_score_drop:
                continue
            doc_key = chunk.doc_id or chunk.point_id
            if doc_key in seen_docs:
                continue
            seen_docs.add(doc_key)
            supporting.append(chunk)
            if len(supporting) >= max_sources:
                break

        sources: list[ChatSource] = []
        for idx, chunk in enumerate(supporting, start=1):
            sources.append(
                ChatSource(
                    citation_id=idx,
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    category=chunk.category,
                    source=chunk.source,
                    snippet=_trim_snippet(_clean_policy_prefix(chunk.content)),
                    score=round(float(chunk.score), 4),
                )
            )
        return supporting, sources

    @staticmethod
    def _has_descriptive_title(chunk: RetrievedChunk, excerpt: str) -> bool:
        title = chunk.title.strip()
        if not title or title == chunk.doc_id:
            return False
        if excerpt.lower().startswith(title.lower()):
            return False
        return True

    def _build_extractive_answer(
        self,
        question: str,
        retrieval_status: str,
        supporting: list[RetrievedChunk],
    ) -> str:
        query_terms = _extract_query_terms(question)

        if len(supporting) == 1:
            chunk = supporting[0]
            excerpt = _select_relevant_sentences(chunk.content, query_terms)
            if self._has_descriptive_title(chunk, excerpt):
                answer = f"{chunk.title}: {excerpt} [1]"
            else:
                answer = f"{excerpt} [1]"
            if retrieval_status == "weak":
                answer = (
                    f"{answer}\n\n"
                    "Note: The available support notes may only partially cover your question; "
                    "please contact customer support if you need additional confirmation."
                )
            return answer

        lines: list[str] = []
        for idx, chunk in enumerate(supporting, start=1):
            excerpt = _select_relevant_sentences(chunk.content, query_terms)
            if self._has_descriptive_title(chunk, excerpt):
                lines.append(f"- {chunk.title} [{idx}]: {excerpt}")
            else:
                lines.append(f"- {excerpt} [{idx}]")

        if retrieval_status == "weak":
            lines.append(
                "Note: The available support notes may only partially cover your question; "
                "please contact customer support if you need additional confirmation."
            )

        return "\n".join(lines)

    def _build_ollama_prompt(
        self,
        question: str,
        retrieval_status: str,
        supporting: list[RetrievedChunk],
    ) -> str:
        context_blocks = []
        for idx, chunk in enumerate(supporting, start=1):
            context_blocks.append(
                f"[{idx}] Title: {chunk.title} | Category: {chunk.category} | "
                f"Source: {chunk.source}\n{chunk.content}"
            )
        joined_context = "\n\n".join(context_blocks)
        weak_instruction = (
            "The retrieval match is WEAK/PARTIAL. Explicitly state that the retrieved evidence "
            "is only partial and clearly point out anything the context does not answer.\n"
            if retrieval_status == "weak"
            else ""
        )

        return (
            "You are a careful customer-support assistant.\n"
            "Answer the user question using ONLY the retrieved support notes below.\n"
            "Do NOT invent facts, URLs, phone numbers, timeframes, or policies not present in "
            "the context. Cite supporting statements using [1], [2], etc.\n"
            f"{weak_instruction}\n"
            f"Retrieved Support Notes:\n{joined_context}\n\n"
            f"Customer Question: {question}\n"
            "Answer:"
        )

    def _try_ollama(
        self,
        question: str,
        retrieval_status: str,
        supporting: list[RetrievedChunk],
    ) -> str | None:
        prompt = self._build_ollama_prompt(question, retrieval_status, supporting)

        try:
            text = call_ollama_generate(
                base_url=self.ollama_base_url,
                model=self.ollama_model,
                prompt=prompt,
                timeout_seconds=self.ollama_timeout_seconds,
                http_client=self._http_client,
            )
            if not text:
                logger.warning("Ollama returned an empty response; falling back to extractive engine.")
                return None
            return text
        except Exception:
            logger.warning(
                "Ollama request failed; falling back to deterministic extractive answer.",
                exc_info=True,
            )
            return None

    def generate_answer(
        self,
        *,
        question: str,
        retrieval: RetrievalResult,
        conversation_id: str | None = None,
    ) -> ChatResponse:
        """Synthesize a cited answer or honest abstention from retrieval results."""
        active_conversation_id = conversation_id or str(uuid4())

        if retrieval.status == "abstained":
            return ChatResponse(
                answer=self._build_abstention_answer(question),
                retrieval_status="abstained",
                sources=[],
                retry=retrieval.retry,
                engine="abstention",
                conversation_id=active_conversation_id,
                fallback_used=False,
            )

        supporting, sources = self._select_sources(retrieval.chunks)
        if not supporting:
            return ChatResponse(
                answer=self._build_abstention_answer(question),
                retrieval_status="abstained",
                sources=[],
                retry=retrieval.retry,
                engine="abstention",
                conversation_id=active_conversation_id,
                fallback_used=False,
            )

        fallback_used = False
        if self.ollama_enabled:
            ollama_answer = self._try_ollama(question, retrieval.status, supporting)
            if ollama_answer is not None:
                return ChatResponse(
                    answer=ollama_answer,
                    retrieval_status=retrieval.status,
                    sources=sources,
                    retry=retrieval.retry,
                    engine="ollama",
                    conversation_id=active_conversation_id,
                    fallback_used=False,
                )
            fallback_used = True

        extractive_answer = self._build_extractive_answer(
            question,
            retrieval.status,
            supporting,
        )
        return ChatResponse(
            answer=extractive_answer,
            retrieval_status=retrieval.status,
            sources=sources,
            retry=retrieval.retry,
            engine="extractive_fallback",
            conversation_id=active_conversation_id,
            fallback_used=fallback_used,
        )
