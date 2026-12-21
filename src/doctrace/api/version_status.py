"""The lifecycle of a document version, shared by the database, the worker and the API."""

from enum import StrEnum


class VersionStatus(StrEnum):
    """Where a document version is in its ingestion lifecycle; stored as `text` + CHECK."""

    QUEUED = "queued"
    PROCESSING = "processing"
    INDEXED = "indexed"
    SUPERSEDED = "superseded"
    FAILED = "failed"
