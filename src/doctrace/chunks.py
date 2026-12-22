"""The unit every step after chunking works on: a passage of a PDF and where it came from."""

from pydantic import BaseModel, ConfigDict


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    filename: str
    page: int
    position: int  # order of the chunk within its document, from 0
    text: str


class ScoredChunk(BaseModel):
    """A chunk with the score the step that ranked it gave it (higher is more relevant)."""

    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    score: float
