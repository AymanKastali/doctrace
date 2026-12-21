from uuid import UUID

from doctrace.engine.documents import ChunkedDocument
from doctrace.engine.frozen_model import FrozenModel


class IndexInput(FrozenModel):
    """A new version's chunks; vectors of `previous_version_id` may be reused."""

    version_id: UUID
    previous_version_id: UUID | None
    chunked: ChunkedDocument


class IndexResult(FrozenModel):
    """What indexing did: points written, how many vectors were reused or embedded, and the time."""

    version_id: UUID
    point_count: int
    reused_count: int  # chunks whose vector came from the previous version
    embedded_count: int  # distinct texts sent to the embedder
    embed_ms: float
    upsert_ms: float
