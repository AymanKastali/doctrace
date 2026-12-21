"""The documents routes on a bare app, with the service replaced by a scripted fake."""

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from uuid import UUID

import pytest
from fastapi import FastAPI, UploadFile
from fastapi.testclient import TestClient

from doctrace.api.ingestion.uploads import (
    InvalidUploadError,
    NotAPdfError,
    UploadRejectedError,
    UploadTooLargeError,
)
from doctrace.api.persistence.documents import DocumentBusyError, DocumentNotFoundError
from doctrace.api.routes import documents
from doctrace.api.schemas.documents import (
    DocumentDetail,
    DocumentView,
    UploadResponse,
    VersionView,
)
from doctrace.api.version_status import VersionStatus

NOW = datetime(2026, 12, 21, tzinfo=UTC)
VERSION = VersionView(
    id=uuid.uuid4(),
    version_number=1,
    status=VersionStatus.QUEUED,
    failure_reason=None,
    sha256="a" * 64,
    size_bytes=10,
    page_count=None,
    chunk_count=None,
    chunks_embedded=None,
    chunks_deleted=None,
    stage_durations_ms={},
    created_at=NOW,
    started_at=None,
    finished_at=None,
)
DOCUMENT = DocumentView(
    id=uuid.uuid4(),
    filename="guide.pdf",
    created_at=NOW,
    latest_version=VERSION,
    indexed_version_id=None,
)
DETAIL = DocumentDetail(**DOCUMENT.model_dump(), versions=[VERSION])


@dataclass
class FakeDocumentService:
    duplicate: bool = False
    upload_error: UploadRejectedError | None = None
    delete_error: Exception | None = None
    uploaded_filenames: list[str | None] = field(default_factory=list)

    async def upload(self, file: UploadFile) -> UploadResponse:
        self.uploaded_filenames.append(file.filename)
        if self.upload_error is not None:
            raise self.upload_error
        return UploadResponse(document=DOCUMENT, version=VERSION, duplicate=self.duplicate)

    async def list_documents(self) -> list[DocumentView]:
        return [DOCUMENT]

    async def get_document(self, document_id: UUID) -> DocumentDetail | None:
        return DETAIL if document_id == DOCUMENT.id else None

    async def delete_document(self, document_id: UUID) -> None:  # noqa: ARG002 - the service's signature
        if self.delete_error is not None:
            raise self.delete_error


def _client(service: FakeDocumentService) -> TestClient:
    app = FastAPI()
    app.include_router(documents.router)
    app.dependency_overrides[documents.get_document_service] = lambda: service
    return TestClient(app)


def test_upload_new_is_202_with_location() -> None:
    service = FakeDocumentService()

    response = _client(service).post(
        "/documents", files={"file": ("guide.pdf", b"%PDF-1.7", "application/pdf")}
    )

    assert response.status_code == 202
    assert response.headers["location"].endswith(f"/documents/{DOCUMENT.id}")
    assert response.json()["duplicate"] is False
    assert response.json()["version"]["id"] == str(VERSION.id)
    assert service.uploaded_filenames == ["guide.pdf"]


def test_upload_duplicate_is_200() -> None:
    response = _client(FakeDocumentService(duplicate=True)).post(
        "/documents", files={"file": ("guide.pdf", b"%PDF-1.7", "application/pdf")}
    )

    assert response.status_code == 200
    assert "location" not in response.headers
    assert response.json()["duplicate"] is True


@pytest.mark.parametrize(
    ("error", "status_code"),
    [
        (NotAPdfError("expected application/pdf"), 415),
        (UploadTooLargeError(10), 413),
        (UploadRejectedError("unreadable upload"), 422),
        (InvalidUploadError("the file is empty"), 422),
    ],
    ids=["not-pdf", "too-large", "invalid", "any-other-rejection"],
)
def test_upload_rejections_map_to_status(error: UploadRejectedError, status_code: int) -> None:
    response = _client(FakeDocumentService(upload_error=error)).post(
        "/documents", files={"file": ("guide.pdf", b"%PDF-1.7", "application/pdf")}
    )

    assert response.status_code == status_code
    assert response.json() == {"detail": str(error)}


def test_upload_without_file_is_422() -> None:
    response = _client(FakeDocumentService()).post("/documents")

    assert response.status_code == 422


def test_list_returns_documents() -> None:
    response = _client(FakeDocumentService()).get("/documents")

    assert response.status_code == 200
    assert [document["id"] for document in response.json()] == [str(DOCUMENT.id)]


def test_get_returns_detail_with_versions() -> None:
    response = _client(FakeDocumentService()).get(f"/documents/{DOCUMENT.id}")

    assert response.status_code == 200
    assert [version["id"] for version in response.json()["versions"]] == [str(VERSION.id)]


def test_get_missing_is_404() -> None:
    response = _client(FakeDocumentService()).get(f"/documents/{uuid.uuid4()}")

    assert response.status_code == 404


def test_delete_is_204() -> None:
    response = _client(FakeDocumentService()).delete(f"/documents/{DOCUMENT.id}")

    assert response.status_code == 204
    assert response.content == b""


def test_delete_missing_is_404() -> None:
    service = FakeDocumentService(delete_error=DocumentNotFoundError(DOCUMENT.id))

    response = _client(service).delete(f"/documents/{DOCUMENT.id}")

    assert response.status_code == 404


def test_delete_busy_is_409() -> None:
    service = FakeDocumentService(delete_error=DocumentBusyError(DOCUMENT.id))

    response = _client(service).delete(f"/documents/{DOCUMENT.id}")

    assert response.status_code == 409
    assert "processing" in response.json()["detail"]
