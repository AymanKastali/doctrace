"""Indexing stage: a version's chunks → points in the vector index, one point per chunk.

Unchanged chunks reuse the previous version's vector when the same model produced it, so only
new text is embedded, and every distinct text is embedded once.
"""

import time
from typing import TYPE_CHECKING

import structlog

from doctrace.engine.documents import Chunk, IndexingError
from doctrace.engine.ports.vector_index import ChunkPoint
from doctrace.engine.stages.indexing.models import IndexResult

if TYPE_CHECKING:
    from collections.abc import Callable
    from uuid import UUID

    from opentelemetry.trace import Tracer

    from doctrace.engine.ports.embedder import DenseEmbedder, DenseVector
    from doctrace.engine.ports.vector_index import VectorIndex
    from doctrace.engine.stages.indexing.models import IndexInput

MILLISECONDS_PER_SECOND = 1000

logger = structlog.get_logger(__name__)


class IndexingStage:
    def __init__(
        self,
        embedder: DenseEmbedder,
        index: VectorIndex,
        embedding_dimensions: int,
        tracer: Tracer,
    ) -> None:
        self._embedder = embedder
        self._index = index
        self._embedding_dimensions = embedding_dimensions
        self._tracer = tracer

    def __call__(self, index_input: IndexInput) -> IndexResult:
        with self._tracer.start_as_current_span("ingestion.index") as span:
            chunks = index_input.chunked.chunks
            reusable_vectors = self._reusable_vectors(index_input.previous_version_id)
            texts_to_embed = _texts_to_embed_by_hash(chunks, reusable_vectors)
            reused_count = sum(1 for chunk in chunks if chunk.content_hash in reusable_vectors)
            new_vectors, embed_ms = _timed(lambda: self._embed(texts_to_embed))
            vectors_by_hash = reusable_vectors | new_vectors
            points = self._points(index_input.version_id, chunks, vectors_by_hash)
            _, upsert_ms = _timed(lambda: self._upsert(points))
            result = IndexResult(
                version_id=index_input.version_id,
                point_count=len(points),
                reused_count=reused_count,
                embedded_count=len(texts_to_embed),
                embed_ms=embed_ms,
                upsert_ms=upsert_ms,
            )
            span.set_attributes(_span_attributes(result))
            _log_result(result)
            return result

    def _reusable_vectors(self, previous_version_id: UUID | None) -> dict[str, DenseVector]:
        """The previous version's vectors by content hash, only those of the current model."""
        if previous_version_id is None:
            return {}
        stored_vectors = self._index.dense_vectors_by_hash(previous_version_id)
        return {
            content_hash: stored.dense_vector
            for content_hash, stored in stored_vectors.items()
            if stored.embedding_model == self._embedder.embedding_model
        }

    def _embed(self, texts_by_hash: dict[str, str]) -> dict[str, DenseVector]:
        if not texts_by_hash:
            return {}
        vectors = self._embedder.embed_documents(list(texts_by_hash.values()))
        self._check_dimensions(vectors)
        return dict(zip(texts_by_hash, vectors, strict=True))

    def _check_dimensions(self, vectors: list[DenseVector]) -> None:
        unexpected_sizes = {len(vector) for vector in vectors} - {self._embedding_dimensions}
        if unexpected_sizes:
            message = (
                f"embedding returned vectors of size {sorted(unexpected_sizes)}, "
                f"expected {self._embedding_dimensions}"
            )
            raise IndexingError(message)

    def _points(
        self, version_id: UUID, chunks: list[Chunk], vectors_by_hash: dict[str, DenseVector]
    ) -> list[ChunkPoint]:
        return [
            ChunkPoint(
                version_id=version_id,
                chunk=chunk,
                dense_vector=vectors_by_hash[chunk.content_hash],
                embedding_model=self._embedder.embedding_model,
            )
            for chunk in chunks
        ]

    def _upsert(self, points: list[ChunkPoint]) -> None:
        # A version without chunks writes nothing, not even an empty batch.
        if points:
            self._index.upsert(points)


def _texts_to_embed_by_hash(
    chunks: list[Chunk], reusable_vectors: dict[str, DenseVector]
) -> dict[str, str]:
    """Distinct texts that need embedding, keyed by content hash, in reading order."""
    return {
        chunk.content_hash: chunk.embedding_text
        for chunk in chunks
        if chunk.content_hash not in reusable_vectors
    }


def _timed[T](operation: Callable[[], T]) -> tuple[T, float]:
    """The operation's result and how long it took, in milliseconds."""
    started = time.perf_counter()
    result = operation()
    elapsed_ms = (time.perf_counter() - started) * MILLISECONDS_PER_SECOND
    return result, elapsed_ms


def _span_attributes(result: IndexResult) -> dict[str, int | float]:
    return {
        "doctrace.point_count": result.point_count,
        "doctrace.reused_count": result.reused_count,
        "doctrace.embedded_count": result.embedded_count,
        "doctrace.embed_ms": result.embed_ms,
        "doctrace.upsert_ms": result.upsert_ms,
    }


def _log_result(result: IndexResult) -> None:
    logger.info(
        "document_indexed",
        version_id=str(result.version_id),
        point_count=result.point_count,
        reused_count=result.reused_count,
        embedded_count=result.embedded_count,
    )
