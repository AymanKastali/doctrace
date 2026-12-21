"""Integration tests against the compose Qdrant; each test gets its own collection."""

import hashlib
import uuid
from collections.abc import Iterator

import httpx
import pytest
from fake_embedder import FakeEmbedder
from opentelemetry.trace import NoOpTracer
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from doctrace.engine.adapters.qdrant.index import (
    DENSE_VECTOR_NAME,
    EMBEDDING_TEXT_FIELD,
    QdrantChunkIndex,
)
from doctrace.engine.documents import (
    Chunk,
    ChunkedDocument,
    IndexingError,
    ServiceUnavailableError,
)
from doctrace.engine.ports.search_index import RRF_K, QueryHits, SearchQuery
from doctrace.engine.ports.vector_index import ChunkPoint
from doctrace.engine.retrieval_errors import RetrievalError, RetrievalUnavailableError
from doctrace.engine.settings import IndexingSettings
from doctrace.engine.stages.indexing.models import IndexInput
from doctrace.engine.stages.indexing.stage import IndexingStage

pytestmark = [
    pytest.mark.integration,
    # Plain HTTP is the design on loopback and the compose network.
    pytest.mark.filterwarnings("ignore:Api key is used with an insecure connection"),
]

DIMENSIONS = 1024
DOCUMENT_A = uuid.UUID("00000000-0000-0000-0000-00000000000a")
DOCUMENT_B = uuid.UUID("00000000-0000-0000-0000-00000000000b")
EMBEDDER = FakeEmbedder(dimensions=DIMENSIONS)


@pytest.fixture
def settings() -> IndexingSettings:
    return IndexingSettings()


@pytest.fixture
def client(settings: IndexingSettings) -> Iterator[QdrantClient]:
    qdrant = QdrantClient(
        url=str(settings.qdrant_url), api_key=settings.qdrant_api_key.get_secret_value()
    )
    yield qdrant
    qdrant.close()


@pytest.fixture
def collection_name(client: QdrantClient) -> Iterator[str]:
    name = f"test_{uuid.uuid4().hex}"
    yield name
    client.delete_collection(name)


def _index(
    client: QdrantClient, collection_name: str, dimensions: int = DIMENSIONS, batch_size: int = 128
) -> QdrantChunkIndex:
    index = QdrantChunkIndex(client, collection_name, dimensions, batch_size)
    index.ensure_collection()
    return index


def _chunk(document_id: uuid.UUID, chunk_index: int, text: str) -> Chunk:
    return Chunk(
        document_id=document_id,
        filename="report.pdf",
        chunk_index=chunk_index,
        text=text,
        embedding_text=text,
        section_path=["Intro"],
        page_start=1,
        page_end=2,
        token_count=len(text.split()),
        content_hash=hashlib.sha256(text.encode()).hexdigest(),
    )


def _points(document_id: uuid.UUID, version_id: uuid.UUID, texts: list[str]) -> list[ChunkPoint]:
    chunks = [_chunk(document_id, index, text) for index, text in enumerate(texts)]
    vectors = EMBEDDER.embed_documents(texts)
    return [
        ChunkPoint(
            version_id=version_id,
            chunk=chunk,
            dense_vector=vector,
            embedding_model=EMBEDDER.embedding_model,
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]


def _version_filter(version_id: uuid.UUID) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(key="version_id", match=models.MatchValue(value=str(version_id)))
        ]
    )


def test_ensure_collection_is_idempotent(client: QdrantClient, collection_name: str) -> None:
    index = _index(client, collection_name)

    index.ensure_collection()

    info = client.get_collection(collection_name)
    vectors = info.config.params.vectors
    assert isinstance(vectors, dict)
    assert vectors[DENSE_VECTOR_NAME].size == DIMENSIONS
    assert vectors[DENSE_VECTOR_NAME].distance == models.Distance.COSINE
    schema_types = {field: schema.data_type for field, schema in info.payload_schema.items()}
    assert schema_types == {
        "document_id": models.PayloadSchemaType.UUID,
        "version_id": models.PayloadSchemaType.UUID,
        EMBEDDING_TEXT_FIELD: models.PayloadSchemaType.TEXT,
    }


def test_ensure_collection_rejects_other_dense_size(
    client: QdrantClient, collection_name: str
) -> None:
    _index(client, collection_name, dimensions=1024)

    with pytest.raises(IndexingError, match=r"1024.*768|768.*1024"):
        _index(client, collection_name, dimensions=768)


def test_ensure_collection_rejects_collection_without_dense_vector(
    client: QdrantClient, collection_name: str
) -> None:
    client.create_collection(
        collection_name,
        vectors_config={
            "other": models.VectorParams(size=DIMENSIONS, distance=models.Distance.COSINE)
        },
    )

    with pytest.raises(IndexingError, match="None"):
        _index(client, collection_name)


def test_upsert_then_vectors_by_hash(client: QdrantClient, collection_name: str) -> None:
    index = _index(client, collection_name, batch_size=2)
    version_id, other_version_id = uuid.uuid4(), uuid.uuid4()
    points = _points(DOCUMENT_A, version_id, ["one", "two", "three", "four", "five"])
    index.upsert(points)
    index.upsert(_points(DOCUMENT_A, other_version_id, ["other"]))

    stored = index.dense_vectors_by_hash(version_id)

    assert set(stored) == {point.chunk.content_hash for point in points}
    for point in points:
        stored_vector = stored[point.chunk.content_hash]
        assert stored_vector.embedding_model == EMBEDDER.embedding_model
        assert stored_vector.dense_vector == pytest.approx(_normalized(point.dense_vector))


def _normalized(vector: list[float]) -> list[float]:
    """Qdrant stores cosine vectors normalized to unit length."""
    length = sum(component * component for component in vector) ** 0.5
    return [component / length for component in vector]


def test_malformed_stored_point_raises_indexing_error(
    client: QdrantClient, collection_name: str
) -> None:
    index = _index(client, collection_name)
    version_id = uuid.uuid4()
    client.upsert(
        collection_name,
        points=[
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector={DENSE_VECTOR_NAME: [1.0] * DIMENSIONS},
                payload={
                    "version_id": str(version_id),
                    "content_hash": 42,
                    "embedding_model": "fake-model",
                },
            )
        ],
        wait=True,
    )

    with pytest.raises(IndexingError, match="content_hash"):
        index.dense_vectors_by_hash(version_id)


def test_bm25_and_dense_queries_filter_by_version(
    client: QdrantClient, collection_name: str
) -> None:
    index = _index(client, collection_name)
    v1, v2 = uuid.uuid4(), uuid.uuid4()
    texts = ["the quarterly revenue grew", "employees joined the company"]
    index.upsert(_points(DOCUMENT_A, v1, texts))
    v2_points = _points(DOCUMENT_A, v2, texts)
    index.upsert(v2_points)
    v2_ids = {str(point.id) for point in v2_points}

    keyword_hits = client.query_points(
        collection_name,
        query=models.TextQuery(text="revenues"),
        using=EMBEDDING_TEXT_FIELD,
        query_filter=_version_filter(v2),
    ).points
    dense_hits = client.query_points(
        collection_name,
        query=v2_points[0].dense_vector,
        using=DENSE_VECTOR_NAME,
        query_filter=_version_filter(v2),
    ).points

    assert [str(hit.id) for hit in keyword_hits] == [str(v2_points[0].id)]
    assert {str(hit.id) for hit in dense_hits} == v2_ids


def test_delete_version_and_document_return_counts(
    client: QdrantClient, collection_name: str
) -> None:
    index = _index(client, collection_name)
    v1, v2, v3 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    index.upsert(_points(DOCUMENT_A, v1, ["a", "b", "c"]))
    index.upsert(_points(DOCUMENT_A, v2, ["d", "e"]))
    index.upsert(_points(DOCUMENT_B, v3, ["f"]))

    assert index.delete_version(v1) == 3
    assert index.delete_document(DOCUMENT_A) == 2
    assert client.count(collection_name, exact=True).count == 1


def test_reindexing_same_version_is_idempotent(client: QdrantClient, collection_name: str) -> None:
    index = _index(client, collection_name)
    stage = IndexingStage(FakeEmbedder(dimensions=DIMENSIONS), index, DIMENSIONS, NoOpTracer())
    chunks = [_chunk(DOCUMENT_A, position, text) for position, text in enumerate(["a", "b"])]
    index_input = IndexInput(
        version_id=uuid.uuid4(),
        previous_version_id=None,
        chunked=ChunkedDocument(chunks=chunks, max_tokens=512, oversized_chunk_count=0),
    )

    stage(index_input)
    stage(index_input)

    assert client.count(collection_name, exact=True).count == 2


def test_qdrant_unreachable_is_service_unavailable() -> None:
    # No compatibility check: its background thread would fail against the closed port too.
    closed_port_client = QdrantClient(
        url="http://127.0.0.1:1", api_key="unused", timeout=1, check_compatibility=False
    )
    index = QdrantChunkIndex(closed_port_client, "unreachable", DIMENSIONS, 128)

    with pytest.raises(ServiceUnavailableError, match="upsert"):
        index.upsert(_points(DOCUMENT_A, uuid.uuid4(), ["secret text"]))

    closed_port_client.close()


class _RejectingClient:
    """Stands in for `QdrantClient`: every upsert is answered with HTTP 400."""

    def upsert(self, *_args: object, **_kwargs: object) -> None:
        raise UnexpectedResponse(400, "Bad Request", b"", httpx.Headers())


def test_qdrant_http_error_is_not_service_unavailable() -> None:
    index = QdrantChunkIndex(_RejectingClient(), "rejecting", DIMENSIONS, 128)  # ty: ignore[invalid-argument-type]

    with pytest.raises(IndexingError, match="upsert") as raised:
        index.upsert(_points(DOCUMENT_A, uuid.uuid4(), ["secret text"]))

    assert not isinstance(raised.value, ServiceUnavailableError)


def test_delete_versions_except_keeps_only_listed(
    client: QdrantClient, collection_name: str
) -> None:
    index = _index(client, collection_name)
    v1, v2, v3 = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    index.upsert(_points(DOCUMENT_A, v1, ["a", "b"]))
    index.upsert(_points(DOCUMENT_A, v2, ["c", "d", "e"]))
    index.upsert(_points(DOCUMENT_B, v3, ["f"]))

    assert index.delete_versions_except([v1]) == 4
    assert client.count(collection_name, exact=True).count == 2
    assert client.count(collection_name, count_filter=_version_filter(v1), exact=True).count == 2


def test_delete_versions_except_nothing_kept_empties_collection(
    client: QdrantClient, collection_name: str
) -> None:
    index = _index(client, collection_name)
    index.upsert(_points(DOCUMENT_A, uuid.uuid4(), ["a", "b"]))

    assert index.delete_versions_except([]) == 2
    assert client.count(collection_name, exact=True).count == 0


def _search_query(text: str, vector_text: str | None = None) -> SearchQuery:
    """A query whose dense vector equals the stored vector of `vector_text` (default: `text`)."""
    (dense_vector,) = EMBEDDER.embed_documents([vector_text or text])
    return SearchQuery(text=text, dense_vector=dense_vector)


def _ids(hits: QueryHits) -> dict[str, list[uuid.UUID]]:
    return {
        "dense": [hit.chunk_id for hit in hits.dense],
        "bm25": [hit.chunk_id for hit in hits.bm25],
        "fused": [hit.chunk_id for hit in hits.fused],
    }


SEARCH_TEXTS = [
    "the quarterly revenue grew by four percent",
    "employees joined the company in spring",
    "the zyxquartz protocol governs data retention",
]


def test_search_returns_only_filtered_versions(client: QdrantClient, collection_name: str) -> None:
    index = _index(client, collection_name)
    old_version, new_version, other_document_version = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    index.upsert(_points(DOCUMENT_A, old_version, SEARCH_TEXTS))
    new_points = _points(DOCUMENT_A, new_version, SEARCH_TEXTS)
    index.upsert(new_points)
    index.upsert(_points(DOCUMENT_B, other_document_version, SEARCH_TEXTS))

    (hits,) = index.search([_search_query("revenue employees zyxquartz")], [new_version], 20)

    new_ids = {point.id for point in new_points}
    for ranked_ids in _ids(hits).values():
        assert ranked_ids
        assert set(ranked_ids) <= new_ids
    assert {chunk.version_id for chunk in hits.chunks.values()} == {new_version}


def test_search_spans_several_versions(client: QdrantClient, collection_name: str) -> None:
    index = _index(client, collection_name)
    version_a, version_b = uuid.uuid4(), uuid.uuid4()
    index.upsert(_points(DOCUMENT_A, version_a, SEARCH_TEXTS))
    index.upsert(_points(DOCUMENT_B, version_b, SEARCH_TEXTS))

    (hits,) = index.search([_search_query("zyxquartz")], [version_a, version_b], 20)

    assert {hits.chunks[hit.chunk_id].document_id for hit in hits.bm25} == {DOCUMENT_A, DOCUMENT_B}


def test_returns_one_triple_per_query_in_order(client: QdrantClient, collection_name: str) -> None:
    index = _index(client, collection_name)
    version_id = uuid.uuid4()
    index.upsert(_points(DOCUMENT_A, version_id, SEARCH_TEXTS))

    results = index.search([_search_query("revenue"), _search_query("employees")], [version_id], 20)

    assert [hits.query for hits in results] == ["revenue", "employees"]


def test_rare_term_found_by_bm25_and_fused(client: QdrantClient, collection_name: str) -> None:
    index = _index(client, collection_name)
    version_id = uuid.uuid4()
    points = _points(DOCUMENT_A, version_id, SEARCH_TEXTS)
    index.upsert(points)

    (hits,) = index.search([_search_query("zyxquartz")], [version_id], 20)

    rare_term_chunk_id = points[2].id
    assert _ids(hits)["bm25"] == [rare_term_chunk_id]
    assert rare_term_chunk_id in _ids(hits)["fused"]


def test_dense_finds_its_vector(client: QdrantClient, collection_name: str) -> None:
    index = _index(client, collection_name)
    version_id = uuid.uuid4()
    points = _points(DOCUMENT_A, version_id, SEARCH_TEXTS)
    index.upsert(points)

    (hits,) = index.search([_search_query("unrelated", SEARCH_TEXTS[1])], [version_id], 20)

    assert _ids(hits)["dense"][0] == points[1].id
    assert hits.dense[0].score == pytest.approx(1.0)


def test_fused_score_is_rrf_of_both_lists(client: QdrantClient, collection_name: str) -> None:
    index = _index(client, collection_name)
    version_id = uuid.uuid4()
    index.upsert(_points(DOCUMENT_A, version_id, SEARCH_TEXTS))

    (hits,) = index.search([_search_query("revenue zyxquartz", SEARCH_TEXTS[1])], [version_id], 20)

    ranked = _ids(hits)
    for hit in hits.fused:
        expected = sum(
            1 / (RRF_K + ranked[name].index(hit.chunk_id))
            for name in ("dense", "bm25")
            if hit.chunk_id in ranked[name]
        )
        assert hit.score == pytest.approx(expected)


def test_limit_caps_every_list(client: QdrantClient, collection_name: str) -> None:
    index = _index(client, collection_name)
    version_id = uuid.uuid4()
    index.upsert(_points(DOCUMENT_A, version_id, SEARCH_TEXTS))

    (hits,) = index.search([_search_query("the revenue zyxquartz employees")], [version_id], 1)

    assert [len(ranked_ids) for ranked_ids in _ids(hits).values()] == [1, 1, 1]


def test_hits_resolve_to_chunks(client: QdrantClient, collection_name: str) -> None:
    index = _index(client, collection_name)
    version_id = uuid.uuid4()
    points = _points(DOCUMENT_A, version_id, SEARCH_TEXTS)
    index.upsert(points)

    (hits,) = index.search([_search_query("zyxquartz")], [version_id], 20)

    referenced = {chunk_id for ranked_ids in _ids(hits).values() for chunk_id in ranked_ids}
    assert referenced == set(hits.chunks)
    rare_term_chunk = hits.chunks[points[2].id]
    assert rare_term_chunk.filename == "report.pdf"
    assert (rare_term_chunk.page_start, rare_term_chunk.page_end) == (1, 2)
    assert rare_term_chunk.text == SEARCH_TEXTS[2]
    assert rare_term_chunk.chunk_index == 2


def test_stopword_only_query_has_empty_bm25(client: QdrantClient, collection_name: str) -> None:
    index = _index(client, collection_name)
    version_id = uuid.uuid4()
    index.upsert(_points(DOCUMENT_A, version_id, SEARCH_TEXTS))

    (hits,) = index.search([_search_query("what is it")], [version_id], 20)

    assert hits.bm25 == []
    assert _ids(hits)["fused"] == _ids(hits)["dense"]


def test_malformed_payload_raises_retrieval_error(
    client: QdrantClient, collection_name: str
) -> None:
    index = _index(client, collection_name)
    version_id, point_id = uuid.uuid4(), uuid.uuid4()
    client.upsert(
        collection_name,
        points=[
            models.PointStruct(
                id=str(point_id),
                vector={DENSE_VECTOR_NAME: [1.0] * DIMENSIONS},
                payload={"version_id": str(version_id), "embedding_text": "secret zyxquartz"},
            )
        ],
        wait=True,
    )

    with pytest.raises(RetrievalError, match=str(point_id)) as raised:
        index.search([_search_query("zyxquartz")], [version_id], 20)

    assert "secret" not in str(raised.value)


def test_missing_collection_raises_retrieval_error(client: QdrantClient) -> None:
    index = QdrantChunkIndex(client, f"missing_{uuid.uuid4().hex}", DIMENSIONS, 128)

    with pytest.raises(RetrievalError, match="search") as raised:
        index.search([_search_query("secret text")], [uuid.uuid4()], 20)

    assert not isinstance(raised.value, RetrievalUnavailableError)


def test_unreachable_qdrant_raises_unavailable() -> None:
    closed_port_client = QdrantClient(
        url="http://127.0.0.1:1", api_key="unused", timeout=1, check_compatibility=False
    )
    index = QdrantChunkIndex(closed_port_client, "unreachable", DIMENSIONS, 128)

    with pytest.raises(RetrievalUnavailableError, match="search") as raised:
        index.search([_search_query("secret text")], [uuid.uuid4()], 20)

    assert "secret" not in str(raised.value)
    closed_port_client.close()
