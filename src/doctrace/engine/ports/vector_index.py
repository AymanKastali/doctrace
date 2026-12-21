"""The port indexing stores chunk points through; the Qdrant adapter implements it."""

from typing import TYPE_CHECKING, Protocol
from uuid import UUID, uuid5

from doctrace.engine.documents import Chunk
from doctrace.engine.frozen_model import FrozenModel
from doctrace.engine.ports.embedder import DenseVector

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence


class StoredVector(FrozenModel):
    """A dense vector already in the index, and the model that produced it."""

    dense_vector: DenseVector
    embedding_model: str


class ChunkPoint(FrozenModel):
    """One chunk of one document version, ready to store with its dense vector."""

    version_id: UUID
    chunk: Chunk
    dense_vector: DenseVector
    embedding_model: str

    @property
    def id(self) -> UUID:
        """Deterministic, so re-indexing a version overwrites its points instead of adding more."""
        return uuid5(self.version_id, str(self.chunk.chunk_index))


class VectorIndex(Protocol):
    """Every method raises `IndexingError` when the index rejects the call.

    `ServiceUnavailableError` (an `IndexingError`) means it could not be reached at all.
    """

    def ensure_collection(self) -> None:
        """Create the index's storage if missing; safe to call on every start."""
        ...

    def dense_vectors_by_hash(self, version_id: UUID) -> dict[str, StoredVector]:
        """The version's stored vectors keyed by chunk `content_hash`; empty when it has none."""
        ...

    def upsert(self, points: Sequence[ChunkPoint]) -> None:
        """Store the points, replacing any with the same id."""
        ...

    def delete_version(self, version_id: UUID) -> int:
        """Remove the version's points; returns how many were removed."""
        ...

    def delete_document(self, document_id: UUID) -> int:
        """Remove every version's points of the document; returns how many were removed."""
        ...

    def delete_versions_except(self, kept_version_ids: Collection[UUID]) -> int:
        """Remove the points of every version not kept; returns how many were removed."""
        ...
