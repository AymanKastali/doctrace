import hashlib
import uuid

import pytest
from fake_embedder import FakeEmbedder
from fake_vector_index import FakeVectorIndex
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Tracer

from doctrace.engine.documents import Chunk, ChunkedDocument, IndexingError
from doctrace.engine.stages.indexing.models import IndexInput, IndexResult
from doctrace.engine.stages.indexing.stage import IndexingStage

DOCUMENT_ID = uuid.UUID("00000000-0000-0000-0000-000000000001")
V1 = uuid.UUID("00000000-0000-0000-0000-0000000000a1")
V2 = uuid.UUID("00000000-0000-0000-0000-0000000000a2")


def _chunk(index: int, text: str, page: int = 1) -> Chunk:
    return Chunk(
        document_id=DOCUMENT_ID,
        filename="report.pdf",
        chunk_index=index,
        text=text,
        embedding_text=text,
        section_path=[],
        page_start=page,
        page_end=page,
        token_count=len(text.split()),
        content_hash=hashlib.sha256(text.encode()).hexdigest(),
    )


def _input(
    texts: list[str], version_id: uuid.UUID = V1, previous_version_id: uuid.UUID | None = None
) -> IndexInput:
    chunks = [_chunk(index, text) for index, text in enumerate(texts)]
    return IndexInput(
        version_id=version_id,
        previous_version_id=previous_version_id,
        chunked=ChunkedDocument(chunks=chunks, max_tokens=512, oversized_chunk_count=0),
    )


def _index(
    tracer: Tracer,
    index_input: IndexInput,
    index: FakeVectorIndex,
    embedder: FakeEmbedder | None = None,
    embedding_dimensions: int = 4,
) -> IndexResult:
    stage = IndexingStage(embedder or FakeEmbedder(), index, embedding_dimensions, tracer)
    return stage(index_input)


def test_first_version_embeds_every_chunk(tracer: Tracer) -> None:
    index = FakeVectorIndex()

    result = _index(tracer, _input(["alpha", "beta", "gamma"]), index)

    assert (result.embedded_count, result.reused_count, result.point_count) == (3, 0, 3)
    stored = index.points_of(V1)
    assert len(stored) == 3
    assert {point.embedding_model for point in stored} == {"fake-model"}


def test_unchanged_chunks_reuse_previous_vectors(tracer: Tracer) -> None:
    index = FakeVectorIndex()
    embedder = FakeEmbedder()
    _index(tracer, _input(["alpha", "beta", "gamma"]), index, embedder)
    v1_vectors = {p.chunk.embedding_text: p.dense_vector for p in index.points_of(V1)}

    result = _index(
        tracer, _input(["alpha", "BETA", "gamma"], V2, previous_version_id=V1), index, embedder
    )

    assert embedder.calls[1] == ["BETA"]
    assert (result.reused_count, result.embedded_count) == (2, 1)
    v2_vectors = {p.chunk.embedding_text: p.dense_vector for p in index.points_of(V2)}
    assert v2_vectors["alpha"] == v1_vectors["alpha"]
    assert v2_vectors["gamma"] == v1_vectors["gamma"]


def test_previous_version_missing_embeds_all(tracer: Tracer) -> None:
    result = _index(
        tracer, _input(["alpha", "beta"], V2, previous_version_id=V1), FakeVectorIndex()
    )

    assert (result.embedded_count, result.reused_count) == (2, 0)


def test_vectors_from_another_model_are_not_reused(tracer: Tracer) -> None:
    index = FakeVectorIndex()
    _index(tracer, _input(["alpha", "beta"]), index, FakeEmbedder(embedding_model="old"))

    result = _index(
        tracer,
        _input(["alpha", "beta"], V2, previous_version_id=V1),
        index,
        FakeEmbedder(embedding_model="new"),
    )

    assert result.reused_count == 0
    assert {point.embedding_model for point in index.points_of(V2)} == {"new"}


def test_duplicate_text_embedded_once_and_kept_twice(tracer: Tracer) -> None:
    index = FakeVectorIndex()
    embedder = FakeEmbedder()
    chunks = [_chunk(0, "disclaimer", page=1), _chunk(1, "disclaimer", page=5)]
    index_input = IndexInput(
        version_id=V1,
        previous_version_id=None,
        chunked=ChunkedDocument(chunks=chunks, max_tokens=512, oversized_chunk_count=0),
    )

    result = _index(tracer, index_input, index, embedder)

    assert result.embedded_count == 1
    assert embedder.calls == [["disclaimer"]]
    stored = index.points_of(V1)
    assert len({point.id for point in stored}) == 2
    assert sorted(point.chunk.page_start for point in stored) == [1, 5]


def test_point_ids_are_deterministic(tracer: Tracer) -> None:
    index = FakeVectorIndex()

    _index(tracer, _input(["alpha", "beta"]), index)
    first_ids = set(index.points)
    _index(tracer, _input(["alpha", "beta"]), index)

    assert set(index.points) == first_ids == {uuid.uuid5(V1, "0"), uuid.uuid5(V1, "1")}


def test_zero_chunks_write_nothing(tracer: Tracer) -> None:
    index = FakeVectorIndex()
    embedder = FakeEmbedder()

    result = _index(tracer, _input([]), index, embedder)

    assert (result.point_count, result.reused_count, result.embedded_count) == (0, 0, 0)
    assert embedder.calls == []
    assert index.upsert_calls == 0


def test_wrong_vector_size_raises(tracer: Tracer) -> None:
    index = FakeVectorIndex()

    with pytest.raises(IndexingError, match="8"):
        _index(tracer, _input(["alpha"]), index, embedding_dimensions=8)

    assert index.upsert_calls == 0


def test_span_and_result(tracer: Tracer, span_exporter: InMemorySpanExporter) -> None:
    result = _index(tracer, _input(["alpha", "beta"]), FakeVectorIndex())

    [span] = span_exporter.get_finished_spans()
    assert span.name == "ingestion.index"
    attributes = span.attributes or {}
    assert attributes["doctrace.point_count"] == result.point_count == 2
    assert attributes["doctrace.reused_count"] == result.reused_count == 0
    assert attributes["doctrace.embedded_count"] == result.embedded_count == 2
    assert attributes["doctrace.embed_ms"] == result.embed_ms >= 0
    assert attributes["doctrace.upsert_ms"] == result.upsert_ms >= 0
    assert result.version_id == V1
