"""Retrieval stage: transformed queries → each query's dense, BM25 and fused hits, merged.

Every query is embedded in one call and searched in one batch, so the stage costs two round
trips however many queries it gets.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import structlog

from doctrace.core.timing import timed
from doctrace.engine.ports.search_index import RRF_K, SearchQuery
from doctrace.engine.retrieval_errors import RetrievalError
from doctrace.engine.stages.retrieval.merge import merge_candidates
from doctrace.engine.stages.retrieval.models import RetrievalResult

if TYPE_CHECKING:
    from opentelemetry.trace import Tracer

    from doctrace.engine.ports.embedder import DenseEmbedder, DenseVector
    from doctrace.engine.ports.search_index import HybridSearchIndex, QueryHits
    from doctrace.engine.stages.retrieval.models import RetrievalInput, RetrievalLimits

logger = structlog.get_logger(__name__)


class RetrievalStage:
    def __init__(
        self,
        embedder: DenseEmbedder,
        search_index: HybridSearchIndex,
        embedding_dimensions: int,
        limits: RetrievalLimits,
        tracer: Tracer,
    ) -> None:
        self._embedder = embedder
        self._search_index = search_index
        self._embedding_dimensions = embedding_dimensions
        self._limits = limits
        self._tracer = tracer

    def __call__(self, retrieval_input: RetrievalInput) -> RetrievalResult:
        with self._tracer.start_as_current_span("chat.retrieval") as span:
            timed_search, elapsed_ms = timed(lambda: self._embed_and_search(retrieval_input))
            candidates = merge_candidates(timed_search.query_hits, self._limits.candidate_limit)
            result = RetrievalResult(
                query_hits=timed_search.query_hits,
                candidates=candidates,
                limits=self._limits,
                rrf_k=RRF_K,
                embedding_model=self._embedder.embedding_model,
                embedding_ms=timed_search.embedding_ms,
                search_ms=timed_search.search_ms,
                elapsed_ms=elapsed_ms,
            )
            telemetry = _telemetry(result, version_count=len(retrieval_input.version_ids))
            span.set_attributes(_span_attributes(telemetry, result.embedding_model))
            logger.info("chunks_retrieved", **telemetry)
            return result

    def _embed_and_search(self, retrieval_input: RetrievalInput) -> _TimedSearch:
        queries = retrieval_input.queries
        dense_vectors, embedding_ms = timed(lambda: self._embedder.embed_queries(queries))
        self._check_dimensions(dense_vectors)
        search_queries = [
            SearchQuery(text=query, dense_vector=dense_vector)
            for query, dense_vector in zip(queries, dense_vectors, strict=True)
        ]
        query_hits, search_ms = timed(
            lambda: self._search_index.search(
                search_queries, retrieval_input.version_ids, self._limits.prefetch_limit
            )
        )
        return _TimedSearch(query_hits=query_hits, embedding_ms=embedding_ms, search_ms=search_ms)

    def _check_dimensions(self, dense_vectors: list[DenseVector]) -> None:
        unexpected_sizes = {len(vector) for vector in dense_vectors} - {self._embedding_dimensions}
        if unexpected_sizes:
            message = (
                f"embedding returned query vectors of size {sorted(unexpected_sizes)}, "
                f"expected {self._embedding_dimensions}"
            )
            raise RetrievalError(message)


@dataclass(frozen=True, slots=True)
class _TimedSearch:
    query_hits: list[QueryHits]
    embedding_ms: float
    search_ms: float


def _telemetry(result: RetrievalResult, version_count: int) -> dict[str, int | float]:
    """Counts, limits and timings only: never a query, filename or chunk text."""
    return {
        "query_count": len(result.query_hits),
        "version_count": version_count,
        "dense_hit_count": sum(len(query_hits.dense) for query_hits in result.query_hits),
        "bm25_hit_count": sum(len(query_hits.bm25) for query_hits in result.query_hits),
        "fused_hit_count": sum(len(query_hits.fused) for query_hits in result.query_hits),
        "candidate_count": len(result.candidates),
        "prefetch_limit": result.limits.prefetch_limit,
        "candidate_limit": result.limits.candidate_limit,
        "rrf_k": result.rrf_k,
        "embedding_ms": result.embedding_ms,
        "search_ms": result.search_ms,
        "ms": result.elapsed_ms,
    }


def _span_attributes(
    telemetry: dict[str, int | float], embedding_model: str
) -> dict[str, int | float | str]:
    attributes: dict[str, int | float | str] = {
        f"doctrace.retrieval_{name}": value for name, value in telemetry.items()
    }
    attributes["doctrace.embedding_model"] = embedding_model
    return attributes
