"""An in-memory vector index for indexing tests."""

from collections.abc import Sequence
from uuid import UUID

from doctrace.engine.ports.vector_index import ChunkPoint, StoredVector


class FakeVectorIndex:
    def __init__(self) -> None:
        self.points: dict[UUID, ChunkPoint] = {}
        self.upsert_calls = 0

    def dense_vectors_by_hash(self, version_id: UUID) -> dict[str, StoredVector]:
        return {
            point.chunk.content_hash: StoredVector(
                dense_vector=point.dense_vector, embedding_model=point.embedding_model
            )
            for point in self.points_of(version_id)
        }

    def upsert(self, points: Sequence[ChunkPoint]) -> None:
        self.upsert_calls += 1
        self.points.update({point.id: point for point in points})

    def delete_version(self, version_id: UUID) -> int:
        doomed = [point.id for point in self.points_of(version_id)]
        for point_id in doomed:
            del self.points[point_id]
        return len(doomed)

    def delete_document(self, document_id: UUID) -> int:
        doomed = [p.id for p in self.points.values() if p.chunk.document_id == document_id]
        for point_id in doomed:
            del self.points[point_id]
        return len(doomed)

    def points_of(self, version_id: UUID) -> list[ChunkPoint]:
        return [point for point in self.points.values() if point.version_id == version_id]
