"""What the API says about documents and their versions; persistence builds these from rows."""

from datetime import datetime
from uuid import UUID

from doctrace.api.version_status import VersionStatus
from doctrace.engine.frozen_model import FrozenModel


class VersionView(FrozenModel):
    """One uploaded file and its ingestion run: status, counts and per-stage timings."""

    id: UUID
    version_number: int
    status: VersionStatus
    failure_reason: str | None
    sha256: str
    size_bytes: int
    page_count: int | None
    chunk_count: int | None
    chunks_embedded: int | None
    chunks_deleted: int | None
    stage_durations_ms: dict[str, float]
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class DocumentView(FrozenModel):
    """A document with its newest version and the version chat currently answers from."""

    id: UUID
    filename: str
    created_at: datetime
    latest_version: VersionView
    indexed_version_id: UUID | None


class DocumentDetail(DocumentView):
    """A document with every version, newest first."""

    versions: list[VersionView]


class UploadResponse(FrozenModel):
    """The document and version an upload created, or the existing ones for a duplicate."""

    document: DocumentView
    version: VersionView
    duplicate: bool
