import pytest
import structlog
from fake_embedder import FakeEmbedder
from fake_search_index import FakeSearchIndex
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Tracer
from pydantic import ValidationError
from retrieval_hits import VERSION_ID, query_hits

from doctrace.engine.ports.search_index import RRF_K, SearchQuery
from doctrace.engine.retrieval_errors import RetrievalError, RetrievalUnavailableError
from doctrace.engine.stages.retrieval.models import (
    RetrievalInput,
    RetrievalLimits,
    RetrievalResult,
)
from doctrace.engine.stages.retrieval.stage import RetrievalStage

QUERIES = ["QUERY-SENTINEL one", "QUERY-SENTINEL two"]
HITS = [query_hits(QUERIES[0], [(1, 0.5), (2, 0.25)]), query_hits(QUERIES[1], [(2, 0.5)])]


def _retrieve(
    tracer: Tracer, search_index: FakeSearchIndex, embedder: FakeEmbedder | None = None
) -> RetrievalResult:
    stage = RetrievalStage(
        embedder or FakeEmbedder(),
        search_index,
        embedding_dimensions=4,
        limits=RetrievalLimits(prefetch_limit=20, candidate_limit=30),
        tracer=tracer,
    )
    return stage(RetrievalInput(queries=QUERIES, version_ids=[VERSION_ID]))


def test_embeds_all_queries_in_one_call(tracer: Tracer) -> None:
    embedder = FakeEmbedder()

    _retrieve(tracer, FakeSearchIndex(hits=HITS), embedder)

    assert embedder.query_calls == [QUERIES]
    assert embedder.calls == []


def test_passes_texts_vectors_versions_and_limit(tracer: Tracer) -> None:
    embedder = FakeEmbedder()
    search_index = FakeSearchIndex(hits=HITS)

    _retrieve(tracer, search_index, embedder)

    expected_queries = [
        SearchQuery(text=query, dense_vector=embedder.query_vector(query)) for query in QUERIES
    ]
    assert search_index.calls == [(expected_queries, [VERSION_ID], 20)]


def test_result_carries_lists_candidates_and_settings(tracer: Tracer) -> None:
    result = _retrieve(tracer, FakeSearchIndex(hits=HITS))

    assert result.query_hits == HITS
    assert [candidate.chunk.chunk_index for candidate in result.candidates] == [2, 1]
    assert result.limits == RetrievalLimits(prefetch_limit=20, candidate_limit=30)
    assert result.rrf_k == RRF_K == 60
    assert result.embedding_model == "fake-model"
    assert result.elapsed_ms >= result.search_ms >= 0
    assert result.embedding_ms >= 0


def test_span_and_log_carry_no_text(tracer: Tracer, span_exporter: InMemorySpanExporter) -> None:
    with structlog.testing.capture_logs() as logs:
        _retrieve(tracer, FakeSearchIndex(hits=HITS))

    (span,) = span_exporter.get_finished_spans()
    attributes = dict(span.attributes or {})
    assert span.name == "chat.retrieval"
    assert attributes["doctrace.retrieval_query_count"] == 2
    assert attributes["doctrace.retrieval_version_count"] == 1
    assert attributes["doctrace.retrieval_dense_hit_count"] == 3
    assert attributes["doctrace.retrieval_bm25_hit_count"] == 3
    assert attributes["doctrace.retrieval_fused_hit_count"] == 3
    assert attributes["doctrace.retrieval_candidate_count"] == 2
    assert attributes["doctrace.retrieval_rrf_k"] == 60
    assert attributes["doctrace.embedding_model"] == "fake-model"
    assert [log["event"] for log in logs] == ["chunks_retrieved"]
    telemetry = f"{attributes} {logs}"
    for sentinel in ("QUERY-SENTINEL", "CHUNK-SENTINEL", "FILENAME-SENTINEL"):
        assert sentinel not in telemetry


@pytest.mark.parametrize("error", [RetrievalError("x"), RetrievalUnavailableError("x")])
def test_errors_propagate(tracer: Tracer, error: RetrievalError) -> None:
    with pytest.raises(type(error)):
        _retrieve(tracer, FakeSearchIndex(error=error))


def test_rejects_query_vectors_of_the_wrong_size(tracer: Tracer) -> None:
    search_index = FakeSearchIndex(hits=HITS)

    with pytest.raises(RetrievalError, match=r"size \[8\], expected 4"):
        _retrieve(tracer, search_index, FakeEmbedder(dimensions=8))

    assert search_index.calls == []


def test_no_hits_is_not_an_error(tracer: Tracer) -> None:
    empty = [query_hits(query, []) for query in QUERIES]

    result = _retrieve(tracer, FakeSearchIndex(hits=empty))

    assert result.candidates == []


@pytest.mark.parametrize(
    "fields",
    [
        {"queries": [], "version_ids": [VERSION_ID]},
        {"queries": ["a"] * 5, "version_ids": [VERSION_ID]},
        {"queries": ["a"], "version_ids": []},
        {"queries": ["   "], "version_ids": [VERSION_ID]},
    ],
    ids=["no-queries", "too-many-queries", "no-versions", "blank-query"],
)
def test_input_rejects_invalid_fields(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        RetrievalInput.model_validate(fields)
