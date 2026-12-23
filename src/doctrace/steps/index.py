"""Index and hybrid search, both in Qdrant: a dense vector per chunk plus a BM25 index on its text.

A search runs a dense and a BM25 search for every query, then fuses all those ranked lists with
Reciprocal Rank Fusion in one call; a chunk found by several searches appears once.
"""

from typing import TYPE_CHECKING
from uuid import NAMESPACE_URL, UUID, uuid5

from qdrant_client import QdrantClient, models

from doctrace.chunks import Chunk, ScoredChunk

if TYPE_CHECKING:
    from doctrace.steps.embed import Vector

DENSE_VECTOR = "dense"
# The payload is `chunk.model_dump()`, so these must stay `Chunk` field names.
TEXT_FIELD = "text"
FILENAME_FIELD = "filename"
# Not a `Chunk` field: written once every chunk is stored, so it marks a fully indexed document.
CONTENT_HASH_FIELD = "content_hash"
RRF_K = 60  # the constant from the original RRF paper, Qdrant's default too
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


class ChunkIndex:
    def __init__(self, client: QdrantClient, collection_name: str) -> None:
        self._client = client
        self._collection_name = collection_name

    def has_documents(self) -> bool:
        """Whether anything can be searched, even a partly indexed file."""
        return self._has_chunks()

    def contains_document(self, filename: str, content_hash: str) -> bool:
        """Whether this exact version of the file is fully indexed."""
        same_version = models.Filter(
            must=[
                _field_equals(FILENAME_FIELD, filename),
                _field_equals(CONTENT_HASH_FIELD, content_hash),
            ]
        )
        return self._has_chunks(same_version)

    def replace_document(
        self, filename: str, content_hash: str, chunks: list[Chunk], vectors: list[Vector]
    ) -> None:
        """Store the chunks, first deleting any earlier upload of the same filename."""
        self._delete_document(filename)
        if not chunks:
            return
        self._create_collection_if_missing(vector_size=len(vectors[0]))
        points = [
            models.PointStruct(
                id=str(_point_id(chunk)), vector={DENSE_VECTOR: vector}, payload=chunk.model_dump()
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self._client.upload_points(self._collection_name, points, wait=True)
        self._client.set_payload(
            self._collection_name,
            payload={CONTENT_HASH_FIELD: content_hash},
            points=_same_file(filename),
        )

    def hybrid_search(
        self, queries: list[str], query_vectors: list[Vector], limit: int
    ) -> list[ScoredChunk]:
        if not self._client.collection_exists(self._collection_name):
            return []
        searches: list[models.Prefetch] = []
        for query, query_vector in zip(queries, query_vectors, strict=True):
            dense_search = models.Prefetch(query=query_vector, using=DENSE_VECTOR, limit=limit)
            bm25_search = models.Prefetch(
                query=models.TextQuery(text=query), using=TEXT_FIELD, limit=limit
            )
            searches.extend([dense_search, bm25_search])
        response = self._client.query_points(
            self._collection_name,
            prefetch=searches,
            query=models.RrfQuery(rrf=models.Rrf(k=RRF_K)),
            limit=limit,
            with_payload=True,
        )
        return [
            ScoredChunk(chunk=Chunk.model_validate(point.payload), score=point.score)
            for point in response.points
        ]

    def _has_chunks(self, matching: models.Filter | None = None) -> bool:
        if not self._client.collection_exists(self._collection_name):
            return False
        return self._client.count(self._collection_name, count_filter=matching).count > 0

    def _delete_document(self, filename: str) -> None:
        if not self._client.collection_exists(self._collection_name):
            return
        self._client.delete(
            self._collection_name,
            points_selector=models.FilterSelector(filter=_same_file(filename)),
            wait=True,
        )

    def _create_collection_if_missing(self, vector_size: int) -> None:
        if self._client.collection_exists(self._collection_name):
            return
        self._client.create_collection(
            self._collection_name,
            vectors_config={
                DENSE_VECTOR: models.VectorParams(size=vector_size, distance=models.Distance.COSINE)
            },
        )
        self._client.create_payload_index(
            self._collection_name, TEXT_FIELD, field_schema=BM25_TEXT_INDEX, wait=True
        )
        self._client.create_payload_index(
            self._collection_name,
            FILENAME_FIELD,
            field_schema=models.PayloadSchemaType.KEYWORD,
            wait=True,
        )


def _same_file(filename: str) -> models.Filter:
    return models.Filter(must=[_field_equals(FILENAME_FIELD, filename)])


def _field_equals(field: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=field, match=models.MatchValue(value=value))


def _point_id(chunk: Chunk) -> UUID:
    """Stable per filename and position: re-indexing a file overwrites, never duplicates."""
    return uuid5(NAMESPACE_URL, f"{chunk.filename}#{chunk.position}")
