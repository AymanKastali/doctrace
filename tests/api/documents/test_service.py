"""DocumentService on a real UploadStore, a fake repository and a fake vector index."""

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from uuid import UUID

import pytest
from fake_vector_index import FakeVectorIndex
from starlette.datastructures import Headers, UploadFile

from doctrace.api.documents.service import DocumentService
from doctrace.api.ingestion.jobs import NewVersion
from doctrace.api.ingestion.uploads import UploadStore
from doctrace.api.schemas.documents import (
    DocumentDetail,
    DocumentView,
    UploadResponse,
    VersionView,
)
from doctrace.api.version_status import VersionStatus
from doctrace.engine.documents import ServiceUnavailableError

pytestmark = pytest.mark.anyio

PDF = b"%PDF-1.7 body"


def _upload_response(version_id: UUID, *, duplicate: bool) -> UploadResponse:
    now = datetime(2026, 12, 21, tzinfo=UTC)
    version = VersionView(
        id=version_id,
        version_number=1,
        status=VersionStatus.QUEUED,
        failure_reason=None,
        sha256="a" * 64,
        size_bytes=len(PDF),
        page_count=None,
        chunk_count=None,
        chunks_embedded=None,
        chunks_deleted=None,
        stage_durations_ms={},
        created_at=now,
        started_at=None,
        finished_at=None,
    )
    document = DocumentView(
        id=uuid.uuid4(),
        filename="guide.pdf",
        created_at=now,
        latest_version=version,
        indexed_version_id=None,
    )
    return UploadResponse(document=document, version=version, duplicate=duplicate)


@dataclass
class FakeRepository:
    duplicate_of: UUID | None = None
    register_error: Exception | None = None
    registered: list[NewVersion] = field(default_factory=list)
    queued_ids_on_delete: list[UUID] = field(default_factory=list)

    async def register_upload(self, new_version: NewVersion) -> UploadResponse:
        self.registered.append(new_version)
        version_id = new_version.version_id
        if self.register_error is not None:
            raise self.register_error
        if self.duplicate_of is not None:
            return _upload_response(self.duplicate_of, duplicate=True)
        return _upload_response(version_id, duplicate=False)

    async def list_documents(self) -> list[DocumentView]:
        return []

    async def get_document(self, document_id: UUID) -> DocumentDetail | None:  # noqa: ARG002 - the repository's signature
        return None

    async def delete_document(self, document_id: UUID) -> list[UUID]:  # noqa: ARG002 - the repository's signature
        return self.queued_ids_on_delete


class UnreachableIndex(FakeVectorIndex):
    def delete_document(self, document_id: UUID) -> int:  # noqa: ARG002 - the port's signature
        msg = "qdrant delete document failed: ResponseHandlingException"
        raise ServiceUnavailableError(msg)


@dataclass
class Harness:
    repository: FakeRepository
    uploads: UploadStore
    index: FakeVectorIndex
    wakes: list[int]

    def service(self) -> DocumentService:
        return DocumentService(
            self.repository, self.uploads, self.index, lambda: self.wakes.append(1)
        )


@pytest.fixture
def harness(tmp_path: Path) -> Harness:
    return Harness(
        repository=FakeRepository(),
        uploads=UploadStore(tmp_path / "uploads", 10_000),
        index=FakeVectorIndex(),
        wakes=[],
    )


def _pdf_upload() -> UploadFile:
    return UploadFile(
        BytesIO(PDF), filename="guide.pdf", headers=Headers({"content-type": "application/pdf"})
    )


async def test_new_upload_keeps_file_and_wakes_worker(harness: Harness) -> None:
    response = await harness.service().upload(_pdf_upload())

    (new_version,) = harness.repository.registered
    version_id = new_version.version_id
    assert response.version.id == version_id
    assert version_id.version == 7
    assert (new_version.filename, new_version.size_bytes) == ("guide.pdf", len(PDF))
    assert harness.uploads.read(version_id) == PDF
    assert harness.wakes == [1]


async def test_duplicate_removes_promoted_file(harness: Harness) -> None:
    harness.repository.duplicate_of = uuid.uuid4()

    response = await harness.service().upload(_pdf_upload())

    (new_version,) = harness.repository.registered
    version_id = new_version.version_id
    assert response.duplicate is True
    assert not harness.uploads.path_for(version_id).exists()
    assert harness.wakes == []


async def test_register_error_removes_promoted_file(harness: Harness) -> None:
    harness.repository.register_error = ConnectionError("postgres gone")

    with pytest.raises(ConnectionError):
        await harness.service().upload(_pdf_upload())

    (new_version,) = harness.repository.registered
    version_id = new_version.version_id
    assert not harness.uploads.path_for(version_id).exists()
    assert list(harness.uploads.path_for(version_id).parent.iterdir()) == []


async def test_promote_error_removes_received_file(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_promote(*_: object) -> None:
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setattr(harness.uploads, "promote", fail_promote)

    with pytest.raises(OSError, match="disk full"):
        await harness.service().upload(_pdf_upload())

    assert harness.repository.registered == []
    assert list((harness.uploads.path_for(uuid.uuid4()).parent).iterdir()) == []


async def test_delete_removes_queued_files(harness: Harness) -> None:
    queued_id = uuid.uuid4()
    harness.uploads.path_for(queued_id).parent.mkdir(parents=True)
    harness.uploads.path_for(queued_id).write_bytes(PDF)
    harness.repository.queued_ids_on_delete = [queued_id]

    await harness.service().delete_document(uuid.uuid4())

    assert not harness.uploads.path_for(queued_id).exists()


async def test_delete_tolerates_qdrant_failure(harness: Harness) -> None:
    harness.index = UnreachableIndex()

    await harness.service().delete_document(uuid.uuid4())
