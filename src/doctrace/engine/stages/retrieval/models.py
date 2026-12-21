from uuid import UUID

from pydantic import Field, PositiveInt

from doctrace.engine.frozen_model import FrozenModel
from doctrace.engine.ports.search_index import QueryHits, RetrievedChunk
from doctrace.engine.questions import MAX_SEARCH_QUERIES, Question


class RetrievalInput(FrozenModel):
    queries: list[Question] = Field(min_length=1, max_length=MAX_SEARCH_QUERIES)
    # The indexed versions of the selected documents: a version still indexing stays unsearched.
    version_ids: list[UUID] = Field(min_length=1)


class RetrievalLimits(FrozenModel):
    """How many hits each search returns, and how many merged candidates the stage keeps."""

    prefetch_limit: PositiveInt
    candidate_limit: PositiveInt


class Candidate(FrozenModel):
    """A chunk found by one or more queries; `score` sums its fused scores over them."""

    chunk: RetrievedChunk
    score: float
    query_indexes: list[int]


class RetrievalResult(FrozenModel):
    """Every query's hit lists, the merged candidates, and the limits and timings behind them."""

    query_hits: list[QueryHits]  # one per query, in input order
    candidates: list[Candidate]  # best first
    limits: RetrievalLimits
    rrf_k: int
    embedding_model: str
    embedding_ms: float
    search_ms: float
    elapsed_ms: float
