from uuid import UUID

from doctrace.engine.documents import NormalizedDocument
from doctrace.engine.frozen_model import FrozenModel


class ChunkInput(FrozenModel):
    document_id: UUID
    filename: str
    normalized: NormalizedDocument
