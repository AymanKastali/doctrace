"""Document use cases behind the HTTP routes: upload, list, get, delete."""

import asyncio
import uuid
from typing import TYPE_CHECKING, Protocol

import structlog

from doctrace.api.ingestion.jobs import NewVersion
from doctrace.engine.documents import IndexingError

if TYPE_CHECKING:
    from collections.abc import Callable
    from uuid import UUID

    from starlette.datastructures import UploadFile

    from doctrace.api.ingestion.uploads import UploadStore
    from doctrace.api.schemas.documents import DocumentDetail, DocumentView, UploadResponse
    from doctrace.engine.ports.vector_index import VectorIndex

logger = structlog.get_logger(__name__)


class DocumentRecords(Protocol):
    """The document repository, as the service uses it."""

    async def register_upload(self, new_version: NewVersion) -> UploadResponse: ...
    async def list_documents(self) -> list[DocumentView]: ...
    async def get_document(self, document_id: UUID) -> DocumentDetail | None: ...
    async def delete_document(self, document_id: UUID) -> list[UUID]: ...


class DocumentService:
    """Keeps uploaded files, database rows and indexed points consistent with each other.

    The routes' one entry point, so reads go through it too even where they only query.
    """

    def __init__(
        self,
        documents: DocumentRecords,
        uploads: UploadStore,
        vector_index: VectorIndex,
        wake_worker: Callable[[], None],
    ) -> None:
        self._documents = documents
        self._uploads = uploads
        self._vector_index = vector_index
        self._wake_worker = wake_worker

    async def upload(self, file: UploadFile) -> UploadResponse:
        """Validate and keep the file, then queue it, or answer with the version that has it.

        Raises `UploadRejectedError` for a file that can't be accepted.
        """
        received = await self._uploads.receive(file)
        # Named before the row exists, so the worker never sees a row without its file.
        version_id = uuid.uuid7()
        new_version = NewVersion(
            version_id=version_id,
            filename=received.filename,
            sha256=received.sha256,
            size_bytes=received.size_bytes,
        )
        try:
            await asyncio.to_thread(self._uploads.promote, received, version_id)
            uploaded = await self._documents.register_upload(new_version)
        except BaseException:
            await asyncio.to_thread(self._uploads.discard, received, version_id)
            raise
        if uploaded.duplicate:
            await asyncio.to_thread(self._uploads.remove, version_id)
        else:
            self._wake_worker()
        return uploaded

    async def list_documents(self) -> list[DocumentView]:
        return await self._documents.list_documents()

    async def get_document(self, document_id: UUID) -> DocumentDetail | None:
        return await self._documents.get_document(document_id)

    async def delete_document(self, document_id: UUID) -> None:
        """Delete the document, its points and any files still queued.

        Raises `DocumentNotFoundError`, or `DocumentBusyError` while a version is processing.
        Points Qdrant fails to delete are invisible to chat and removed by the startup sweep.
        """
        queued_version_ids = await self._documents.delete_document(document_id)
        for version_id in queued_version_ids:
            await asyncio.to_thread(self._uploads.remove, version_id)
        try:
            deleted_count = await asyncio.to_thread(self._vector_index.delete_document, document_id)
        except IndexingError as error:
            logger.warning("document_points_kept", document_id=str(document_id), error=str(error))
            return
        logger.info("document_deleted", document_id=str(document_id), deleted_count=deleted_count)
