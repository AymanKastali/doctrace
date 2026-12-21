"""Documents and versions in the app database: uploads, the ingestion queue, cutover, delete.

`document_versions` doubles as the ingestion queue: a `queued` row is a job, claimed with
`FOR UPDATE SKIP LOCKED`. Every method runs in its own transaction, and the integrity rules
(one live version per file, one indexed version per document) are the database's to enforce.
"""

from collections import defaultdict
from typing import TYPE_CHECKING

from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.exc import IntegrityError

from doctrace.api.ingestion.jobs import IngestionJob
from doctrace.api.persistence.models import LIVE_VERSION_STATUSES, Document, DocumentVersion
from doctrace.api.schemas.documents import (
    DocumentDetail,
    DocumentView,
    UploadResponse,
    VersionView,
)
from doctrace.api.version_status import VersionStatus

if TYPE_CHECKING:
    from uuid import UUID

    from sqlalchemy import Row, Select, Update
    from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

    from doctrace.api.ingestion.jobs import IngestionOutcome, NewVersion

LIVE_SHA256_INDEX = "uq_document_versions_live_sha256"
VERSION_COLUMNS = DocumentVersion.__table__.columns


class DocumentNotFoundError(Exception):
    """No document has the given id."""


class DocumentBusyError(Exception):
    """The document has a version being processed, so it can't be deleted yet."""


class VersionNotProcessingError(Exception):
    """A cutover was attempted for a version that is no longer claimed."""


class DocumentRepository:
    """Reads and writes documents and their versions; returns API schemas, never rows."""

    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def register_upload(self, new_version: NewVersion) -> UploadResponse:
        """Queue a new version, or return the live version that already holds this file."""
        try:
            return await self._insert_upload(new_version)
        except IntegrityError as error:
            if _violated_constraint(error) != LIVE_SHA256_INDEX:
                raise
        # A concurrent upload of the same file won between our check and insert; this time
        # the check finds its version and answers with it as a duplicate.
        return await self._insert_upload(new_version)

    async def claim_next(self) -> IngestionJob | None:
        """Mark the oldest queued version `processing` and return it; None if none is queued."""
        oldest_queued = (
            select(DocumentVersion.id)
            .where(DocumentVersion.status == VersionStatus.QUEUED)
            .order_by(DocumentVersion.created_at, DocumentVersion.id)
            .limit(1)
            .with_for_update(skip_locked=True)
            .scalar_subquery()
        )
        claim = (
            update(DocumentVersion)
            .where(DocumentVersion.id == oldest_queued)
            .values(status=VersionStatus.PROCESSING, started_at=func.now())
            .returning(DocumentVersion.id, DocumentVersion.document_id)
        )
        async with self._engine.begin() as connection:
            claimed = (await connection.execute(claim)).one_or_none()
            if claimed is None:
                return None
            return await _job(connection, claimed.id, claimed.document_id)

    async def complete(self, job: IngestionJob, outcome: IngestionOutcome) -> None:
        """Cut over: the indexed version becomes superseded, this one becomes indexed."""
        supersede_indexed = (
            update(DocumentVersion)
            .where(DocumentVersion.document_id == job.document_id)
            .where(DocumentVersion.status == VersionStatus.INDEXED)
            .values(status=VersionStatus.SUPERSEDED)
        )
        mark_indexed = (
            update(DocumentVersion)
            .where(DocumentVersion.id == job.version_id)
            .where(DocumentVersion.status == VersionStatus.PROCESSING)
            .values(
                status=VersionStatus.INDEXED,
                page_count=outcome.page_count,
                chunk_count=outcome.chunk_count,
                chunks_embedded=outcome.chunks_embedded,
                stage_durations_ms=outcome.stage_durations_ms,
                finished_at=func.now(),
            )
        )
        async with self._engine.begin() as connection:
            await connection.execute(supersede_indexed)
            marked = await connection.execute(mark_indexed)
            if marked.rowcount != 1:
                # Raising rolls back the supersede too, so the document keeps its indexed version.
                raise VersionNotProcessingError(job.version_id)

    async def record_deleted_chunks(self, version_id: UUID, count: int) -> None:
        await self._update_version(version_id, chunks_deleted=count)

    async def fail(self, version_id: UUID, reason: str) -> None:
        await self._update_version(
            version_id, status=VersionStatus.FAILED, failure_reason=reason, finished_at=func.now()
        )

    async def requeue(self, version_id: UUID) -> None:
        """Put a claimed version back in the queue, to be processed again from the start."""
        async with self._engine.begin() as connection:
            await connection.execute(_requeue_processing().where(DocumentVersion.id == version_id))

    async def requeue_processing(self) -> int:
        """Put every claimed version back in the queue; returns how many."""
        async with self._engine.begin() as connection:
            requeued = await connection.execute(_requeue_processing())
        return requeued.rowcount

    async def indexed_version_ids(self) -> list[UUID]:
        indexed = select(DocumentVersion.id).where(DocumentVersion.status == VersionStatus.INDEXED)
        async with self._engine.connect() as connection:
            return list((await connection.scalars(indexed)).all())

    async def list_documents(self) -> list[DocumentView]:
        """Every document, newest first."""
        async with self._engine.connect() as connection:
            details = await _document_details(connection, _versions_with_documents())
        return [_summary(detail) for detail in details]

    async def get_document(self, document_id: UUID) -> DocumentDetail | None:
        versions = _versions_with_documents().where(Document.id == document_id)
        async with self._engine.connect() as connection:
            details = await _document_details(connection, versions)
        return details[0] if details else None

    async def delete_document(self, document_id: UUID) -> list[UUID]:
        """Delete the document and its versions; returns the ids of the queued ones deleted.

        Raises `DocumentNotFoundError`, or `DocumentBusyError` while a version is processing.
        """
        locked_versions = (
            select(DocumentVersion.id, DocumentVersion.status)
            .where(DocumentVersion.document_id == document_id)
            .with_for_update()
        )
        async with self._engine.begin() as connection:
            versions = (await connection.execute(locked_versions)).all()
            is_processing = any(row.status == VersionStatus.PROCESSING for row in versions)
            if is_processing:
                raise DocumentBusyError(document_id)
            deleted = await connection.execute(delete(Document).where(Document.id == document_id))
            if deleted.rowcount == 0:
                raise DocumentNotFoundError(document_id)
        return [row.id for row in versions if row.status == VersionStatus.QUEUED]

    async def _insert_upload(self, new_version: NewVersion) -> UploadResponse:
        async with self._engine.begin() as connection:
            duplicate = await _live_upload_with_hash(connection, new_version.sha256)
            if duplicate is not None:
                return duplicate
            document_id = await _locked_document_id(connection, new_version.filename)
            version_number = await _next_version_number(connection, document_id)
            await connection.execute(
                insert(DocumentVersion).values(
                    id=new_version.version_id,
                    document_id=document_id,
                    version_number=version_number,
                    sha256=new_version.sha256,
                    size_bytes=new_version.size_bytes,
                )
            )
            return await _upload_response(
                connection, document_id, new_version.version_id, duplicate=False
            )

    async def _update_version(self, version_id: UUID, **values: object) -> None:
        async with self._engine.begin() as connection:
            await connection.execute(
                update(DocumentVersion).where(DocumentVersion.id == version_id).values(**values)
            )


def _violated_constraint(error: IntegrityError) -> str | None:
    diagnostics = getattr(error.orig, "diag", None)
    return getattr(diagnostics, "constraint_name", None)


async def _live_upload_with_hash(connection: AsyncConnection, sha256: str) -> UploadResponse | None:
    live_version = select(DocumentVersion.id, DocumentVersion.document_id).where(
        DocumentVersion.sha256 == sha256,
        DocumentVersion.status.in_(LIVE_VERSION_STATUSES),
    )
    found = (await connection.execute(live_version)).one_or_none()
    if found is None:
        return None
    return await _upload_response(connection, found.document_id, found.id, duplicate=True)


async def _locked_document_id(connection: AsyncConnection, filename: str) -> UUID:
    """The document with this filename, created if new; locked so version numbers don't race."""
    # A no-op update on conflict, so RETURNING yields the existing row's id and locks it.
    upsert = (
        postgres_insert(Document)
        .values(filename=filename)
        .on_conflict_do_update(index_elements=[Document.filename], set_={"filename": filename})
        .returning(Document.id)
    )
    return (await connection.execute(upsert)).scalar_one()


async def _next_version_number(connection: AsyncConnection, document_id: UUID) -> int:
    highest = select(func.coalesce(func.max(DocumentVersion.version_number), 0)).where(
        DocumentVersion.document_id == document_id
    )
    return (await connection.execute(highest)).scalar_one() + 1


async def _upload_response(
    connection: AsyncConnection, document_id: UUID, version_id: UUID, *, duplicate: bool
) -> UploadResponse:
    detail, version = await _document_and_version(connection, document_id, version_id)
    return UploadResponse(document=_summary(detail), version=version, duplicate=duplicate)


async def _job(connection: AsyncConnection, version_id: UUID, document_id: UUID) -> IngestionJob:
    detail, version = await _document_and_version(connection, document_id, version_id)
    return IngestionJob(
        version_id=version_id,
        document_id=document_id,
        version_number=version.version_number,
        filename=detail.filename,
        previous_version_id=detail.indexed_version_id,
    )


async def _document_and_version(
    connection: AsyncConnection, document_id: UUID, version_id: UUID
) -> tuple[DocumentDetail, VersionView]:
    versions = _versions_with_documents().where(Document.id == document_id)
    (detail,) = await _document_details(connection, versions)
    (version,) = [version for version in detail.versions if version.id == version_id]
    return detail, version


def _requeue_processing() -> Update:
    return (
        update(DocumentVersion)
        .where(DocumentVersion.status == VersionStatus.PROCESSING)
        .values(status=VersionStatus.QUEUED, started_at=None)
    )


def _versions_with_documents() -> Select:
    """Every version with its document's columns, newest document first, newest version first."""
    return (
        select(
            *VERSION_COLUMNS,
            Document.filename.label("document_filename"),
            Document.created_at.label("document_created_at"),
        )
        .join(Document, Document.id == DocumentVersion.document_id)
        .order_by(
            Document.created_at.desc(), Document.id.desc(), DocumentVersion.version_number.desc()
        )
    )


async def _document_details(connection: AsyncConnection, versions: Select) -> list[DocumentDetail]:
    """Group version rows (ordered by document, newest version first) into document details."""
    rows_by_document: dict[UUID, list[Row]] = defaultdict(list)
    for row in (await connection.execute(versions)).all():
        rows_by_document[row.document_id].append(row)
    return [_detail(rows) for rows in rows_by_document.values()]


def _detail(rows: list[Row]) -> DocumentDetail:
    newest_row = rows[0]
    versions = [VersionView.model_validate(row, from_attributes=True) for row in rows]
    indexed_version_ids = (
        version.id for version in versions if version.status == VersionStatus.INDEXED
    )
    return DocumentDetail(
        id=newest_row.document_id,
        filename=newest_row.document_filename,
        created_at=newest_row.document_created_at,
        latest_version=versions[0],
        indexed_version_id=next(indexed_version_ids, None),
        versions=versions,
    )


def _summary(detail: DocumentDetail) -> DocumentView:
    return DocumentView.model_validate(detail.model_dump(exclude={"versions"}))
