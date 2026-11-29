"""FastEmbed lifecycle management and text vectorization service."""

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from app.core.errors import EmbeddingBackendError

logger = logging.getLogger(__name__)


def _to_float_list(vector: Any) -> list[float]:
    """Convert a NumPy array or sequence returned by FastEmbed into list[float]."""
    if hasattr(vector, "tolist"):
        raw = vector.tolist()
    else:
        raw = list(vector)
    return [float(value) for value in raw]


class EmbeddingService:
    """Manages FastEmbed model initialization and document/query embeddings."""

    def __init__(
        self,
        model_name: str,
        cache_dir: Path | str | None = None,
        *,
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._model = model
        self._dimension: int | None = None

    @property
    def is_ready(self) -> bool:
        """Return True once the embedding model and vector dimension are initialized."""
        return self._model is not None and self._dimension is not None

    @property
    def dimension(self) -> int:
        """Return the dynamically derived embedding dimension."""
        if self._dimension is None:
            self.initialize()
        if self._dimension is None:  # pragma: no cover - defensive guard
            raise EmbeddingBackendError("Embedding dimension could not be determined.")
        return self._dimension

    def initialize(self) -> None:
        """Load the configured FastEmbed model once and determine vector dimension."""
        try:
            if self._model is None:
                import fastembed

                cache_arg: str | None = None
                if self.cache_dir is not None:
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                    cache_arg = str(self.cache_dir)

                self._model = fastembed.TextEmbedding(
                    model_name=self.model_name,
                    cache_dir=cache_arg,
                )

            if self._dimension is None:
                self._dimension = self._resolve_dimension()
        except EmbeddingBackendError:
            raise
        except Exception as exc:
            logger.exception("Failed to initialize FastEmbed model '%s'", self.model_name)
            raise EmbeddingBackendError(
                "Failed to initialize the text embedding model."
            ) from exc

    def _resolve_dimension(self) -> int:
        """Derive embedding dimension from model metadata or a single query probe."""
        model = self._model
        if model is None:
            raise EmbeddingBackendError("Embedding model is not initialized.")

        model_dim = getattr(model, "embedding_size", None)
        if isinstance(model_dim, int) and model_dim > 0:
            return model_dim

        probe = self.embed_query("dimension probe")
        if not probe:
            raise EmbeddingBackendError("Embedding probe returned an empty vector.")
        return len(probe)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of knowledge-base passages into plain float vectors."""
        if not texts:
            return []

        if self._model is None:
            self.initialize()

        model = self._model
        assert model is not None

        try:
            if callable(getattr(model, "passage_embed", None)):
                vectors: Iterable[Any] = model.passage_embed(texts)
            else:
                vectors = model.embed(texts)

            result = [_to_float_list(vec) for vec in vectors]
            if len(result) != len(texts):
                raise EmbeddingBackendError(
                    "Embedding model returned an unexpected number of document vectors."
                )
            return result
        except EmbeddingBackendError:
            raise
        except Exception as exc:
            logger.exception("Document embedding failed for model '%s'", self.model_name)
            raise EmbeddingBackendError(
                "Failed to compute embeddings for knowledge-base documents."
            ) from exc

    def embed_query(self, text: str) -> list[float]:
        """Embed a single user search query into a plain float vector."""
        cleaned = text.strip()
        if not cleaned:
            raise EmbeddingBackendError("Cannot embed an empty query.")

        if self._model is None:
            self.initialize()

        model = self._model
        assert model is not None

        try:
            if callable(getattr(model, "query_embed", None)):
                vectors = list(model.query_embed([cleaned]))
            else:
                vectors = list(model.embed([cleaned]))

            if not vectors:
                raise EmbeddingBackendError("Embedding model returned no vector for query.")
            return _to_float_list(vectors[0])
        except EmbeddingBackendError:
            raise
        except Exception as exc:
            logger.exception("Query embedding failed for model '%s'", self.model_name)
            raise EmbeddingBackendError("Failed to compute embedding for query.") from exc
