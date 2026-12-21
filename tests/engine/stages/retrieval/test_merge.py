import pytest
from retrieval_hits import chunk, query_hits

from doctrace.engine.ports.search_index import QueryHits, ScoredHit
from doctrace.engine.stages.retrieval.merge import merge_candidates


def _ranking(queries: list[QueryHits], limit: int = 30) -> list[tuple[int, float, list[int]]]:
    return [
        (candidate.chunk.chunk_index, candidate.score, candidate.query_indexes)
        for candidate in merge_candidates(queries, limit)
    ]


def test_sums_fused_scores_across_queries() -> None:
    queries = [query_hits("q0", [(1, 0.5), (2, 0.25)]), query_hits("q1", [(2, 0.5)])]

    assert _ranking(queries) == [(2, 0.75, [0, 1]), (1, 0.5, [0])]


def test_chunk_found_by_two_queries_is_merged() -> None:
    queries = [query_hits("q0", [(7, 0.1)]), query_hits("q1", [(7, 0.2)])]

    candidates = merge_candidates(queries, limit=30)

    assert len(candidates) == 1
    assert candidates[0].chunk == chunk(7)
    assert candidates[0].score == pytest.approx(0.3)
    assert candidates[0].query_indexes == [0, 1]


def test_two_query_chunk_outranks_an_equal_single() -> None:
    queries = [query_hits("q0", [(1, 0.4), (2, 0.4)]), query_hits("q1", [(2, 0.1)])]

    assert [index for index, _, _ in _ranking(queries)] == [2, 1]


def test_ties_keep_first_seen_order() -> None:
    queries = [query_hits("q0", [(3, 0.2), (1, 0.2)]), query_hits("q1", [(2, 0.2)])]

    assert [index for index, _, _ in _ranking(queries)] == [3, 1, 2]


def test_cut_to_limit() -> None:
    queries = [query_hits("q0", [(1, 0.3), (2, 0.2), (3, 0.1)])]

    assert [index for index, _, _ in _ranking(queries, limit=2)] == [1, 2]


def test_cut_keeps_fewer_than_limit() -> None:
    assert len(_ranking([query_hits("q0", [(1, 0.3)])], limit=30)) == 1


def test_no_queries_no_candidates() -> None:
    assert merge_candidates([], limit=30) == []


def test_ignores_dense_and_bm25_lists() -> None:
    only_fused = query_hits("q0", [(1, 0.3)])
    extra = ScoredHit(chunk_id=chunk(2).chunk_id, score=0.9)
    queries = [
        only_fused.model_copy(
            update={
                "dense": [extra],
                "bm25": [extra],
                "chunks": {**only_fused.chunks, chunk(2).chunk_id: chunk(2)},
            }
        )
    ]

    assert _ranking(queries) == [(1, 0.3, [0])]
