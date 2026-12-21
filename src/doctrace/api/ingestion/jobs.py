"""What the ingestion queue takes in, hands to the worker, and records back."""

from uuid import UUID

from doctrace.engine.frozen_model import FrozenModel


class NewVersion(FrozenModel):
    """An accepted upload to queue as a version of the document named `filename`."""

    version_id: UUID
    filename: str
    sha256: str
    size_bytes: int


class IngestionJob(FrozenModel):
    """A claimed version to process; `previous_version_id` was indexed when it was claimed."""

    version_id: UUID
    document_id: UUID
    version_number: int
    filename: str
    previous_version_id: UUID | None


class IngestionOutcome(FrozenModel):
    """What processing produced for a version, recorded at cutover."""

    page_count: int
    chunk_count: int
    chunks_embedded: int
    stage_durations_ms: dict[str, float]
