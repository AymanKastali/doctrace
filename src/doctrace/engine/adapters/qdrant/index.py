"""Stores chunk points in one Qdrant collection: a dense vector each, BM25 on their text.

Every point carries its `version_id`, so readers filter on the indexed versions and a new
version's points stay invisible until Postgres marks it indexed.
"""

from contextlib import contextmanager
from itertools import batched
from typing import TYPE_CHECKING

from pydantic import ValidationError
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ApiException, ResponseHandlingException

from doctrace.engine.documents import IndexingError, ServiceUnavailableError
from doctrace.engine.ports.vector_index import StoredVector

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Generator, Mapping, Sequence
    from uuid import UUID

    from doctrace.engine.ports.vector_index import ChunkPoint
    from doctrace.engine.settings import IndexingSettings

DENSE_VECTOR_NAME = "dense"
EMBEDDING_TEXT_FIELD = "embedding_text"
DOCUMENT_ID_FIELD = "document_id"
VERSION_ID_FIELD = "version_id"
CONTENT_HASH_FIELD = "content_hash"
EMBEDDING_MODEL_FIELD = "embedding_model"
SCROLL_PAGE_SIZE = 256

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
def open_qdrant_index(settings: IndexingSettings) -> Generator[QdrantVectorIndex]:
    """Yield the index on its own Qdrant client; close the client on exit."""
    client = QdrantClient(
        url=str(settings.qdrant_url), api_key=settings.qdrant_api_key.get_secret_value()
    )
    try:
        yield QdrantVectorIndex(
            client,
            settings.qdrant_collection,
            settings.embedding_dimensions,
            settings.upsert_batch_size,
        )
    finally:
        client.close()


class QdrantVectorIndex:
    """Implements `VectorIndex`; Qdrant failures surface as `IndexingError` naming the step.

    Transport failures (Qdrant unreachable) are `ServiceUnavailableError`, so callers can retry.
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
        self._call_qdrant("ensure collection", self._ensure_collection)

    def dense_vectors_by_hash(self, version_id: UUID) -> dict[str, StoredVector]:
        return self._call_qdrant("read vectors", lambda: self._dense_vectors_by_hash(version_id))

    def upsert(self, points: Sequence[ChunkPoint]) -> None:
        self._call_qdrant("upsert", lambda: self._upsert(points))

    def delete_version(self, version_id: UUID) -> int:
        return self._call_qdrant(
            "delete version", lambda: self._delete(_matching(VERSION_ID_FIELD, version_id))
        )

    def delete_document(self, document_id: UUID) -> int:
        return self._call_qdrant(
            "delete document", lambda: self._delete(_matching(DOCUMENT_ID_FIELD, document_id))
        )

    def delete_versions_except(self, kept_version_ids: Collection[UUID]) -> int:
        return self._call_qdrant(
            "delete other versions",
            lambda: self._delete(_not_matching_any(VERSION_ID_FIELD, kept_version_ids)),
        )

    def _call_qdrant[T](self, step: str, operation: Callable[[], T]) -> T:
        try:
            return operation()
        except ResponseHandlingException as error:
            # Raised for transport failures: the server was never reached or never answered.
            raise ServiceUnavailableError(self._failure_message(step, error)) from error
        except ApiException as error:
            raise IndexingError(self._failure_message(step, error)) from error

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
