"""Merges each query's fused hits into one ranked candidate list.

A fused score is already the sum of `1 / (k + rank)` over a query's dense and BM25 lists, so
summing it over the queries is reciprocal rank fusion over every list of every query: a chunk
several queries find rises above one only a single query finds.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from doctrace.engine.stages.retrieval.models import Candidate

if TYPE_CHECKING:
    from collections.abc import Sequence
    from uuid import UUID

    from doctrace.engine.ports.search_index import QueryHits, RetrievedChunk


def merge_candidates(query_hits: Sequence[QueryHits], limit: int) -> list[Candidate]:
    """The chunks every query found, best summed score first; ties keep first-found order."""
    merged_by_chunk_id: dict[UUID, _MergedChunk] = {}
    for query_index, one_query_hits in enumerate(query_hits):
        for hit in one_query_hits.fused:
            chunk = one_query_hits.chunks[hit.chunk_id]
            merged_chunk = merged_by_chunk_id.setdefault(hit.chunk_id, _MergedChunk(chunk))
            merged_chunk.add(hit.score, query_index)
    # A stable sort, so equal scores stay in first-found order.
    ranked_chunks = sorted(
        merged_by_chunk_id.values(), key=lambda merged_chunk: merged_chunk.score, reverse=True
    )
    return [merged_chunk.to_candidate() for merged_chunk in ranked_chunks[:limit]]


@dataclass(slots=True)
class _MergedChunk:
    chunk: RetrievedChunk
    score: float = 0.0
    query_indexes: list[int] = field(default_factory=list)

    def add(self, fused_score: float, query_index: int) -> None:
        self.score += fused_score
        self.query_indexes.append(query_index)

    def to_candidate(self) -> Candidate:
        return Candidate(chunk=self.chunk, score=self.score, query_indexes=self.query_indexes)
