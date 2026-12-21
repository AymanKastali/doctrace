from uuid import UUID

from doctrace_engine.documents import NormalizedDocument
from doctrace_engine.frozen_model import FrozenModel


class ChunkInput(FrozenModel):
    document_id: UUID
    filename: str
    normalized: NormalizedDocument
