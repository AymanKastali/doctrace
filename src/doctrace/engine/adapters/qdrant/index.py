"""Stores and searches chunk points in one Qdrant collection: a dense vector each, BM25 on text.

Every point carries its `version_id`, so searches filter on the indexed versions and a new
version's points stay invisible until Postgres marks it indexed.
"""

from contextlib import contextmanager
from dataclasses import dataclass, fields
from itertools import batched
from typing import TYPE_CHECKING
from uuid import UUID

from pydantic import ValidationError
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ApiException, ResponseHandlingException

from doctrace.engine.adapters.failure_errors import INDEXING_FAILURES, RETRIEVAL_FAILURES
from doctrace.engine.documents import IndexingError
from doctrace.engine.ports.search_index import RRF_K, QueryHits, RetrievedChunk, ScoredHit
from doctrace.engine.ports.vector_index import StoredVector
from doctrace.engine.retrieval_errors import RetrievalError

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Generator, Mapping, Sequence

    # `qdrant_client.models.QueryResponse` is fastembed's type; a query batch answers with this one.
    from qdrant_client.http.models import QueryResponse

    from doctrace.engine.adapters.failure_errors import RaisedErrorTypes
    from doctrace.engine.ports.search_index import SearchQuery
    from doctrace.engine.ports.vector_index import ChunkPoint
    from doctrace.engine.settings import IndexingSettings

DENSE_VECTOR_NAME = "dense"
CHUNK_ID_FIELD = "chunk_id"
EMBEDDING_TEXT_FIELD = "embedding_text"
DOCUMENT_ID_FIELD = "document_id"
VERSION_ID_FIELD = "version_id"
CONTENT_HASH_FIELD = "content_hash"
EMBEDDING_MODEL_FIELD = "embedding_model"
SCROLL_PAGE_SIZE = 256
# A search reads what citations and the inspector show; the point id is the chunk id.
RETRIEVED_CHUNK_FIELDS = tuple(
    name for name in RetrievedChunk.model_fields if name != CHUNK_ID_FIELD
)
RETURNED_PAYLOAD = models.PayloadSelectorInclude(include=list(RETRIEVED_CHUNK_FIELDS))

UUID_INDEX = models.PayloadSchemaType.UUID
BM25_TEXT_INDEX = models.TextIndexParams(
    type=models.TextIndexType.TEXT,
    tokenizer=models.TokenizerType.WORD,
    lowercase=True,
    stemmer=models.SnowballParams(
        type=models.Snowball.SNOWBALL, language=models.SnowballLanguage.ENGLISH
    ),
    stopwords=models.Language.ENGLISH,
    scoring=models.TextScoringParams(type=models.TextScoringType.BM25),
)
PAYLOAD_INDEXES: Mapping[str, models.PayloadSchemaType | models.TextIndexParams] = {
    DOCUMENT_ID_FIELD: UUID_INDEX,
    VERSION_ID_FIELD: UUID_INDEX,
    EMBEDDING_TEXT_FIELD: BM25_TEXT_INDEX,
}


@contextmanager
def open_qdrant_index(settings: IndexingSettings) -> Generator[QdrantChunkIndex]:
    """Yield the index on its own Qdrant client; close the client on exit."""
    client = QdrantClient(
        url=str(settings.qdrant_url), api_key=settings.qdrant_api_key.get_secret_value()
    )
    try:
        yield QdrantChunkIndex(
            client,
            settings.qdrant_collection,
            settings.embedding_dimensions,
            settings.upsert_batch_size,
        )
    finally:
        client.close()


class QdrantChunkIndex:
    """Implements `VectorIndex` and `HybridSearchIndex`; failures name the step that failed.

    Indexing failures are `IndexingError`s, search failures `RetrievalError`s; an unreachable
    Qdrant is their retryable subclass (`ServiceUnavailableError`, `RetrievalUnavailableError`).
    """

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        embedding_dimensions: int,
        upsert_batch_size: int,
    ) -> None:
        self._client = client
        self._collection_name = collection_name
        self._embedding_dimensions = embedding_dimensions
        self._upsert_batch_size = upsert_batch_size

    def ensure_collection(self) -> None:
        """Create the collection and its payload indexes if missing; safe to call on every start."""
        self._call_qdrant("ensure collection", self._ensure_collection, INDEXING_FAILURES)

    def dense_vectors_by_hash(self, version_id: UUID) -> dict[str, StoredVector]:
        return self._call_qdrant(
            "read vectors", lambda: self._dense_vectors_by_hash(version_id), INDEXING_FAILURES
        )

    def upsert(self, points: Sequence[ChunkPoint]) -> None:
        self._call_qdrant("upsert", lambda: self._upsert(points), INDEXING_FAILURES)

    def delete_version(self, version_id: UUID) -> int:
        return self._call_qdrant(
            "delete version",
            lambda: self._delete(_matching(VERSION_ID_FIELD, version_id)),
            INDEXING_FAILURES,
        )

    def delete_document(self, document_id: UUID) -> int:
        return self._call_qdrant(
            "delete document",
            lambda: self._delete(_matching(DOCUMENT_ID_FIELD, document_id)),
            INDEXING_FAILURES,
        )

    def delete_versions_except(self, kept_version_ids: Collection[UUID]) -> int:
        return self._call_qdrant(
            "delete other versions",
            lambda: self._delete(_not_matching_any(VERSION_ID_FIELD, kept_version_ids)),
            INDEXING_FAILURES,
        )

    def search(
        self, queries: Sequence[SearchQuery], version_ids: Collection[UUID], limit: int
    ) -> list[QueryHits]:
        return self._call_qdrant(
            "search", lambda: self._search(queries, version_ids, limit), RETRIEVAL_FAILURES
        )

    def _call_qdrant[T](
        self, step: str, operation: Callable[[], T], failures: RaisedErrorTypes
    ) -> T:
        try:
            return operation()
        except ResponseHandlingException as error:
            # Raised for transport failures: the server was never reached or never answered.
            raise failures.unreachable(self._failure_message(step, error)) from error
        except ApiException as error:
            raise failures.rejected(self._failure_message(step, error)) from error

    def _failure_message(self, step: str, error: ApiException) -> str:
        # Only the error type: the server's message may quote payload text.
        return f"qdrant {step} on collection {self._collection_name} failed: {type(error).__name__}"

    def _ensure_collection(self) -> None:
        if self._client.collection_exists(self._collection_name):
            self._check_dense_size()
        else:
            self._client.create_collection(
                self._collection_name,
                vectors_config={
                    DENSE_VECTOR_NAME: models.VectorParams(
                        size=self._embedding_dimensions, distance=models.Distance.COSINE
                    )
                },
            )
        # Always, so a crash between creating the collection and its indexes is repaired.
        for field_name, field_schema in PAYLOAD_INDEXES.items():
            self._client.create_payload_index(
                self._collection_name, field_name, field_schema=field_schema, wait=True
            )

    def _check_dense_size(self) -> None:
        collection = self._client.get_collection(self._collection_name)
        vectors = collection.config.params.vectors
        named_vectors = vectors if isinstance(vectors, dict) else {}
        dense_params = named_vectors.get(DENSE_VECTOR_NAME)
        existing_size = dense_params.size if dense_params else None
        if existing_size != self._embedding_dimensions:
            message = (
                f"collection {self._collection_name} holds dense vectors of size "
                f"{existing_size}, but the embedding model produces "
                f"{self._embedding_dimensions}; re-index into a new collection"
            )
            raise IndexingError(message)

    def _dense_vectors_by_hash(self, version_id: UUID) -> dict[str, StoredVector]:
        stored_vectors: dict[str, StoredVector] = {}
        next_page = None
        while True:
            records, next_page = self._client.scroll(
                self._collection_name,
                scroll_filter=_matching(VERSION_ID_FIELD, version_id),
                limit=SCROLL_PAGE_SIZE,
                offset=next_page,
                with_payload=[CONTENT_HASH_FIELD, EMBEDDING_MODEL_FIELD],
                with_vectors=[DENSE_VECTOR_NAME],
            )
            stored_vectors.update(_stored_vector_by_hash(record) for record in records)
            if next_page is None:
                return stored_vectors

    def _upsert(self, points: Sequence[ChunkPoint]) -> None:
        for batch in batched(points, self._upsert_batch_size, strict=False):
            self._client.upsert(
                self._collection_name,
                points=[_to_point_struct(point) for point in batch],
                wait=True,
            )

    def _search(
        self, queries: Sequence[SearchQuery], version_ids: Collection[UUID], limit: int
    ) -> list[QueryHits]:
        """One batch holding every query's dense, BM25 and fused search, answered in that order."""
        in_versions = _matching_any(VERSION_ID_FIELD, version_ids)
        requests_per_query = [
            _HybridRequests.for_query(query, in_versions, limit) for query in queries
        ]
        batch = [
            request
            for query_requests in requests_per_query
            for request in query_requests.in_batch_order()
        ]
        responses = self._client.query_batch_points(self._collection_name, requests=batch)
        responses_per_query = batched(responses, _HybridRequests.count(), strict=True)
        return [
            query_requests.hits_from(query, query_responses)
            for query, query_requests, query_responses in zip(
                queries, requests_per_query, responses_per_query, strict=True
            )
        ]

    def _delete(self, matching_points: models.Filter) -> int:
        # Counted just before deleting; exact while the ingestion pipeline is the only writer.
        matching_count = self._client.count(
            self._collection_name, count_filter=matching_points, exact=True
        ).count
        self._client.delete(
            self._collection_name,
            points_selector=models.FilterSelector(filter=matching_points),
            wait=True,
        )
        return matching_count


def _matching(field_name: str, value: UUID) -> models.Filter:
    condition = models.FieldCondition(key=field_name, match=models.MatchValue(value=str(value)))
    return models.Filter(must=[condition])


def _matching_any(field_name: str, values: Collection[UUID]) -> models.Filter:
    wanted = models.MatchAny(any=[str(value) for value in values])
    return models.Filter(must=[models.FieldCondition(key=field_name, match=wanted)])


def _not_matching_any(field_name: str, kept_values: Collection[UUID]) -> models.Filter:
    """Points whose field holds none of the values; every point when no value is kept."""
    if not kept_values:
        return models.Filter()
    kept = models.MatchAny(any=[str(value) for value in kept_values])
    return models.Filter(must_not=[models.FieldCondition(key=field_name, match=kept)])


def _stored_vector_by_hash(record: models.Record) -> tuple[str, StoredVector]:
    payload = record.payload
    named_vectors = record.vector
    has_requested_fields = payload is not None and isinstance(named_vectors, dict)
    if not has_requested_fields:
        raise _malformed_point_error(record)
    try:
        stored_vector = StoredVector.model_validate(
            {
                "dense_vector": named_vectors[DENSE_VECTOR_NAME],
                "embedding_model": payload[EMBEDDING_MODEL_FIELD],
            }
        )
        content_hash = payload[CONTENT_HASH_FIELD]
    except (KeyError, ValidationError) as error:
        raise _malformed_point_error(record) from error
    if not isinstance(content_hash, str):
        raise _malformed_point_error(record)
    return content_hash, stored_vector


def _malformed_point_error(record: models.Record) -> IndexingError:
    return IndexingError(
        f"qdrant point {record.id} lacks a valid {CONTENT_HASH_FIELD}, "
        f"{EMBEDDING_MODEL_FIELD} or {DENSE_VECTOR_NAME} vector"
    )


def _to_point_struct(point: ChunkPoint) -> models.PointStruct:
    payload = {
        **point.chunk.model_dump(mode="json"),
        VERSION_ID_FIELD: str(point.version_id),
        EMBEDDING_MODEL_FIELD: point.embedding_model,
    }
    return models.PointStruct(
        id=str(point.id), vector={DENSE_VECTOR_NAME: point.dense_vector}, payload=payload
    )


@dataclass(frozen=True, slots=True)
class _HybridRequests:
    """One query's three searches, sent and read back in the order of these fields."""

    dense: models.QueryRequest
    bm25: models.QueryRequest
    fused: models.QueryRequest

    @classmethod
    def for_query(
        cls, query: SearchQuery, in_versions: models.Filter, limit: int
    ) -> _HybridRequests:
        """The query's three requests, filtered inside each search so no other version ranks."""
        dense_search = models.Prefetch(
            query=query.dense_vector, using=DENSE_VECTOR_NAME, filter=in_versions, limit=limit
        )
        bm25_search = models.Prefetch(
            query=models.TextQuery(text=query.text),
            using=EMBEDDING_TEXT_FIELD,
            filter=in_versions,
            limit=limit,
        )
        fused_search = models.QueryRequest(
            prefetch=[dense_search, bm25_search],
            query=models.RrfQuery(rrf=models.Rrf(k=RRF_K)),
            limit=limit,
            with_payload=RETURNED_PAYLOAD,
        )
        return cls(
            dense=_search_request(dense_search),
            bm25=_search_request(bm25_search),
            fused=fused_search,
        )

    @classmethod
    def count(cls) -> int:
        return len(fields(cls))

    def in_batch_order(self) -> list[models.QueryRequest]:
        return [self.dense, self.bm25, self.fused]

    def hits_from(self, query: SearchQuery, responses: Sequence[QueryResponse]) -> QueryHits:
        """Read the responses to `in_batch_order`, in that order, back into the query's hits."""
        dense_points, bm25_points, fused_points = (response.points for response in responses)
        every_point = [*dense_points, *bm25_points, *fused_points]
        return QueryHits(
            query=query.text,
            dense=_scored_hits(dense_points),
            bm25=_scored_hits(bm25_points),
            fused=_scored_hits(fused_points),
            chunks={chunk.chunk_id: chunk for chunk in map(_retrieved_chunk, every_point)},
        )


def _search_request(search: models.Prefetch) -> models.QueryRequest:
    """The same search as a top-level request, returning the chunk payload with its hits."""
    return models.QueryRequest(
        query=search.query,
        using=search.using,
        filter=search.filter,
        limit=search.limit,
        with_payload=RETURNED_PAYLOAD,
    )


def _scored_hits(ranked_points: list[models.ScoredPoint]) -> list[ScoredHit]:
    return [ScoredHit(chunk_id=UUID(str(point.id)), score=point.score) for point in ranked_points]


def _retrieved_chunk(point: models.ScoredPoint) -> RetrievedChunk:
    if point.payload is None:
        raise _malformed_hit_error(point)
    payload_with_id = {**point.payload, CHUNK_ID_FIELD: point.id}
    try:
        return RetrievedChunk.model_validate(payload_with_id)
    except ValidationError as error:
        raise _malformed_hit_error(point) from error


def _malformed_hit_error(point: models.ScoredPoint) -> RetrievalError:
    # Field names only: a validation message would quote the payload's text.
    expected_fields = ", ".join(RETRIEVED_CHUNK_FIELDS)
    return RetrievalError(f"qdrant point {point.id} lacks a valid {expected_fields}")
