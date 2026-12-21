"""Document endpoints: upload a PDF, list documents, show one with its versions, delete one."""

from http import HTTPStatus
from typing import Annotated
from uuid import UUID  # noqa: TC003 - FastAPI reads path parameter types at runtime

from fastapi import APIRouter, Depends, HTTPException, Request, Response, UploadFile

from doctrace.api.documents.service import DocumentService
from doctrace.api.ingestion.uploads import (
    NotAPdfError,
    UploadRejectedError,
    UploadTooLargeError,
)
from doctrace.api.persistence.documents import DocumentBusyError, DocumentNotFoundError
from doctrace.api.schemas.documents import DocumentDetail, DocumentView, UploadResponse

# Most specific first: the base class, last, catches any rejection added later.
STATUS_BY_REJECTION: dict[type[UploadRejectedError], HTTPStatus] = {
    NotAPdfError: HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
    UploadTooLargeError: HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
    UploadRejectedError: HTTPStatus.UNPROCESSABLE_ENTITY,
}
DOCUMENT_NOT_FOUND = "document not found"
DOCUMENT_BUSY = "a version of this document is processing; delete it once that finishes"

router = APIRouter(prefix="/documents", tags=["documents"])


def get_document_service(request: Request) -> DocumentService:
    return request.app.state.document_service


DocumentServiceDependency = Annotated[DocumentService, Depends(get_document_service)]


@router.post(
    "",
    status_code=HTTPStatus.ACCEPTED,
    responses={
        HTTPStatus.OK: {"model": UploadResponse, "description": "The file is already uploaded"},
        HTTPStatus.REQUEST_ENTITY_TOO_LARGE: {"description": "The file is over the size cap"},
        HTTPStatus.UNSUPPORTED_MEDIA_TYPE: {"description": "The file is not a PDF"},
    },
)
async def upload_document(
    file: UploadFile, request: Request, response: Response, service: DocumentServiceDependency
) -> UploadResponse:
    """Queue a PDF for ingestion (202), or return the version that already has it (200)."""
    try:
        uploaded = await service.upload(file)
    except UploadRejectedError as error:
        raise HTTPException(_status_for(error), str(error)) from error
    if uploaded.duplicate:
        response.status_code = HTTPStatus.OK
    else:
        document_url = request.url_for("get_document", document_id=uploaded.document.id)
        response.headers["Location"] = str(document_url)
    return uploaded


def _status_for(rejection: UploadRejectedError) -> HTTPStatus:
    """The status of the first class the rejection is an instance of; the base class is last."""
    matching_statuses = (
        status
        for rejection_class, status in STATUS_BY_REJECTION.items()
        if isinstance(rejection, rejection_class)
    )
    return next(matching_statuses)


@router.get("")
async def list_documents(service: DocumentServiceDependency) -> list[DocumentView]:
    """Every document with its newest version, newest first."""
    return await service.list_documents()


@router.get("/{document_id}", responses={HTTPStatus.NOT_FOUND: {"description": "No such document"}})
async def get_document(document_id: UUID, service: DocumentServiceDependency) -> DocumentDetail:
    """A document with every version's status, counts and per-stage timings."""
    document = await service.get_document(document_id)
    if document is None:
        raise HTTPException(HTTPStatus.NOT_FOUND, DOCUMENT_NOT_FOUND)
    return document


@router.delete(
    "/{document_id}",
    status_code=HTTPStatus.NO_CONTENT,
    responses={
        HTTPStatus.NOT_FOUND: {"description": "No such document"},
        HTTPStatus.CONFLICT: {"description": "A version is processing"},
    },
)
async def delete_document(document_id: UUID, service: DocumentServiceDependency) -> None:
    """Delete a document, its versions and its indexed chunks."""
    try:
        await service.delete_document(document_id)
    except DocumentNotFoundError as error:
        raise HTTPException(HTTPStatus.NOT_FOUND, DOCUMENT_NOT_FOUND) from error
    except DocumentBusyError as error:
        raise HTTPException(HTTPStatus.CONFLICT, DOCUMENT_BUSY) from error
