"""The port retrieval searches chunks through; the Qdrant adapter implements it."""

from typing import TYPE_CHECKING, Protocol
from uuid import UUID

from doctrace.engine.frozen_model import FrozenModel
from doctrace.engine.ports.embedder import DenseVector

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

# The constant from the original RRF paper (Cormack et al., 2009): a hit ranked first by one
# search cannot outweigh hits that both searches rank well.
RRF_K = 60


class SearchQuery(FrozenModel):
    """One query, as BM25 reads it (`text`) and as dense search reads it (`dense_vector`)."""

    text: str
    dense_vector: DenseVector


class RetrievedChunk(FrozenModel):
    """A stored chunk with what citations and the inspector show: where it is and what it says."""

    chunk_id: UUID
    version_id: UUID
    document_id: UUID
    filename: str
    chunk_index: int
    text: str
    section_path: list[str]
    page_start: int
    page_end: int


class ScoredHit(FrozenModel):
    """A ranked hit; its score is cosine, BM25 or RRF by list, so compare it only within one."""

    chunk_id: UUID
    score: float


class QueryHits(FrozenModel):
    """One query's three ranked lists, best first; `chunks` resolves every hit in them."""

    query: str
    dense: list[ScoredHit]
    bm25: list[ScoredHit]
    fused: list[ScoredHit]  # dense and BM25 fused with reciprocal rank fusion, `k = RRF_K`
    chunks: dict[UUID, RetrievedChunk]


class HybridSearchIndex(Protocol):
    """Finds chunks by meaning (dense) and by words (BM25), and fuses the two rankings."""

    def search(
        self, queries: Sequence[SearchQuery], version_ids: Collection[UUID], limit: int
    ) -> list[QueryHits]:
        """Each query's dense, BM25 and fused hits, at most `limit` each, in query order.

        Only chunks of `version_ids` are searched. Raises `RetrievalUnavailableError` when the
        index is unreachable and `RetrievalError` when it rejects the search.
        """
        ...
