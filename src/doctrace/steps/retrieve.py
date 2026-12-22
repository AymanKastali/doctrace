"""Hybrid retrieval: embed every search query, then search dense + BM25 and fuse with RRF."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from doctrace.chunks import ScoredChunk
    from doctrace.steps.embed import Embedder
    from doctrace.steps.index import ChunkIndex

# Wide on purpose: the reranker, not retrieval, decides what reaches the model.
CANDIDATE_COUNT = 20


def retrieve(index: ChunkIndex, embedder: Embedder, queries: list[str]) -> list[ScoredChunk]:
    query_vectors = embedder.embed_queries(queries)
    return index.hybrid_search(queries, query_vectors, CANDIDATE_COUNT)
