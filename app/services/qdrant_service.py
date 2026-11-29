"""Qdrant vector database client, collection validation, and search service."""

import logging
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from qdrant_client import QdrantClient, models

from app.core.errors import RetrievalBackendError
from app.models.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


class QdrantService:
    """Manages local persistent or cloud Qdrant connectivity and vector operations."""

    def __init__(
        self,
        *,
        mode: Literal["local", "cloud"],
        collection_name: str,
        storage_path: Path | None = None,
        url: str | None = None,
        api_key: SecretStr | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self.mode = mode
        self.collection_name = collection_name
        self.storage_path = storage_path
        self.url = url
        self.api_key = api_key
        self._client = client
        self._connected = client is not None

    @property
    def is_connected(self) -> bool:
        """Return True when a Qdrant client instance is active."""
        return self._connected and self._client is not None

    def connect(self) -> None:
        """Open the configured Qdrant client without silent cloud-to-local fallback."""
        if self._client is not None:
            self._connected = True
            return

        try:
            if self.mode == "local":
                if self.storage_path is None:
                    raise ValueError("Qdrant storage_path is required when mode is 'local'.")
                self.storage_path.mkdir(parents=True, exist_ok=True)
                self._client = QdrantClient(path=str(self.storage_path))
                self._connected = True
                return

            if not self.url or self.api_key is None or not self.api_key.get_secret_value().strip():
                raise ValueError("Qdrant Cloud requires both url and api_key.")

            # Pass decrypted secret directly to QdrantClient and never log it.
            self._client = QdrantClient(
                url=self.url,
                api_key=self.api_key.get_secret_value(),
            )
            self._connected = True
        except Exception as exc:
            self._connected = False
            logger.exception("Failed to initialize Qdrant client in '%s' mode", self.mode)
            raise RetrievalBackendError(
                "Could not connect to the configured Qdrant vector database."
            ) from exc

    def _require_client(self) -> QdrantClient:
        if self._client is None:
            raise RetrievalBackendError("Qdrant client is not connected.")
        return self._client

    def ensure_collection(self, embedding_dimension: int) -> None:
        """Create the collection if missing, or validate vector size and cosine distance."""
        client = self._require_client()

        if not client.collection_exists(self.collection_name):
            client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=embedding_dimension,
                    distance=models.Distance.COSINE,
                ),
            )
            return

        info = client.get_collection(self.collection_name)
        vectors_cfg = info.config.params.vectors

        if not isinstance(vectors_cfg, models.VectorParams):
            raise ValueError(
                f"Existing collection '{self.collection_name}' uses an incompatible "
                "named/multi-vector configuration instead of single cosine VectorParams."
            )

        if vectors_cfg.size != embedding_dimension:
            raise ValueError(
                f"Collection '{self.collection_name}' vector dimension mismatch: "
                f"expected {embedding_dimension}, found {vectors_cfg.size}."
            )

        if vectors_cfg.distance != models.Distance.COSINE:
            raise ValueError(
                f"Collection '{self.collection_name}' distance metric mismatch: "
                f"expected Cosine, found {vectors_cfg.distance}."
            )

    def upsert_points(self, points: list[models.PointStruct]) -> None:
        """Idempotently upsert embedded points into the configured collection."""
        if not points:
            return

        client = self._require_client()
        try:
            client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
        except Exception as exc:
            logger.exception("Failed to upsert points into collection '%s'", self.collection_name)
            raise RetrievalBackendError(
                "Failed to store knowledge-base vectors in Qdrant."
            ) from exc

    def search(
        self,
        query_vector: list[float],
        limit: int,
        score_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        """Query Qdrant using query_points and return normalized RetrievedChunk models."""
        client = self._require_client()
        try:
            response = client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=limit,
                with_payload=True,
                score_threshold=score_threshold,
            )
        except Exception as exc:
            logger.exception("Qdrant query_points failed on collection '%s'", self.collection_name)
            raise RetrievalBackendError(
                "Failed to search the Qdrant knowledge base."
            ) from exc

        results: list[RetrievedChunk] = []
        for point in getattr(response, "points", []):
            payload = point.payload or {}
            results.append(
                RetrievedChunk(
                    point_id=str(point.id),
                    doc_id=str(payload.get("doc_id", "")),
                    title=str(payload.get("title", "")),
                    category=str(payload.get("category", "")),
                    source=str(payload.get("source", "")),
                    content=str(payload.get("content", "")),
                    score=float(point.score),
                    chunk_index=int(payload.get("chunk_index", 0)),
                )
            )
        return results

    def count_points(self) -> int:
        """Return the exact number of indexed points in the collection."""
        if self._client is None:
            return 0

        try:
            if not self._client.collection_exists(self.collection_name):
                return 0
            count_result = self._client.count(
                collection_name=self.collection_name,
                exact=True,
            )
            return int(count_result.count)
        except Exception as exc:
            logger.exception("Failed to count points in collection '%s'", self.collection_name)
            raise RetrievalBackendError(
                "Failed to inspect the Qdrant collection status."
            ) from exc

    def close(self) -> None:
        """Close the Qdrant client cleanly to release local file locks on Windows."""
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                logger.warning("Ignored error while closing Qdrant client", exc_info=True)
            finally:
                self._client = None
                self._connected = False
