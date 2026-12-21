"""Uploaded PDFs on disk: received in a temporary file, then kept as `<version_id>.pdf`.

A file stays until its version finishes processing, so a queued upload survives a restart.
"""

import hashlib
import unicodedata
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

import anyio

from doctrace.api.ingestion.failures import IngestionFailedError
from doctrace.engine.frozen_model import FrozenModel

if TYPE_CHECKING:
    from uuid import UUID

    from starlette.datastructures import UploadFile

PDF_CONTENT_TYPE = "application/pdf"
PDF_MAGIC = b"%PDF-"
READ_CHUNK_BYTES = 1024 * 1024
MAX_FILENAME_BYTES = 255
PARTIAL_SUFFIX = ".part"
PATH_SEPARATORS = ("/", "\\")
CONTROL_CHARACTER_CATEGORY = "Cc"


class UploadRejectedError(Exception):
    """The upload can't be accepted; the message is safe to show the user."""


class NotAPdfError(UploadRejectedError):
    """The upload isn't a PDF: wrong content type or no `%PDF-` header."""


class UploadTooLargeError(UploadRejectedError):
    """The upload is larger than the configured cap."""

    def __init__(self, max_bytes: int) -> None:
        super().__init__(f"upload exceeds {max_bytes} bytes")


class InvalidUploadError(UploadRejectedError):
    """The upload is malformed: empty, or without a usable filename."""


class UploadMissingError(IngestionFailedError):
    """A queued version's file is gone, so there is nothing to process."""

    def __init__(self) -> None:
        super().__init__("upload file missing")


class ReceivedUpload(FrozenModel):
    """An upload in its temporary file, with what receiving it learned about it."""

    temporary_path: Path
    filename: str
    sha256: str
    size_bytes: int


class UploadStore:
    """Keeps uploaded PDFs in `directory`, refusing any larger than `max_bytes`."""

    def __init__(self, directory: Path, max_bytes: int) -> None:
        self._directory = directory
        self._max_bytes = max_bytes

    async def receive(self, file: UploadFile) -> ReceivedUpload:
        """Validate the upload and stream it to a temporary file, hashing it on the way."""
        filename = sanitize_filename(file.filename)
        if file.content_type != PDF_CONTENT_TYPE:
            msg = f"expected {PDF_CONTENT_TYPE}, got {file.content_type}"
            raise NotAPdfError(msg)
        await anyio.Path(self._directory).mkdir(parents=True, exist_ok=True)
        temporary_path = self._directory / f"{uuid.uuid4()}{PARTIAL_SUFFIX}"
        try:
            sha256, size_bytes = await self._copy_checked(file, temporary_path)
        except BaseException:
            await anyio.Path(temporary_path).unlink(missing_ok=True)
            raise
        return ReceivedUpload(
            temporary_path=temporary_path, filename=filename, sha256=sha256, size_bytes=size_bytes
        )

    def promote(self, upload: ReceivedUpload, version_id: UUID) -> None:
        """Keep the upload as the file of `version_id`."""
        upload.temporary_path.replace(self.path_for(version_id))

    def path_for(self, version_id: UUID) -> Path:
        """Where the version's file is kept while it waits for processing."""
        return self._directory / f"{version_id}.pdf"

    def read(self, version_id: UUID) -> bytes:
        """The version's PDF; raises `UploadMissingError` when its file is gone."""
        try:
            return self.path_for(version_id).read_bytes()
        except FileNotFoundError as error:
            raise UploadMissingError from error

    def remove(self, version_id: UUID) -> None:
        """Remove the version's file; one that is already gone is fine."""
        self.path_for(version_id).unlink(missing_ok=True)

    def discard(self, upload: ReceivedUpload, version_id: UUID) -> None:
        """Remove an upload whose version was never registered, promoted or not."""
        upload.temporary_path.unlink(missing_ok=True)
        self.remove(version_id)

    def remove_partials(self) -> int:
        """Remove temporary files a crashed request left behind; returns how many."""
        if not self._directory.exists():
            return 0
        partial_files = list(self._directory.glob(f"*{PARTIAL_SUFFIX}"))
        for partial_file in partial_files:
            partial_file.unlink(missing_ok=True)
        return len(partial_files)

    async def _copy_checked(self, file: UploadFile, destination: Path) -> tuple[str, int]:
        """Copy the upload, enforcing the cap and the PDF header; returns its sha256 and size."""
        digest = hashlib.sha256()
        size_bytes = 0
        async with await anyio.open_file(destination, "wb") as target:
            while chunk := await file.read(READ_CHUNK_BYTES):
                is_first_chunk = size_bytes == 0
                has_pdf_header = chunk.startswith(PDF_MAGIC)
                if is_first_chunk and not has_pdf_header:
                    msg = "the file is not a PDF (no %PDF- header)"
                    raise NotAPdfError(msg)
                size_bytes += len(chunk)
                if size_bytes > self._max_bytes:
                    raise UploadTooLargeError(self._max_bytes)
                digest.update(chunk)
                await target.write(chunk)
        if size_bytes == 0:
            msg = "the file is empty"
            raise InvalidUploadError(msg)
        return digest.hexdigest(), size_bytes


def sanitize_filename(raw_filename: str | None) -> str:
    """The name the user gave, without any path, control characters or surrounding blanks."""
    last_segment = raw_filename or ""
    for separator in PATH_SEPARATORS:
        last_segment = last_segment.rsplit(separator, 1)[-1]
    composed = unicodedata.normalize("NFC", last_segment)
    printable = "".join(
        character
        for character in composed
        if unicodedata.category(character) != CONTROL_CHARACTER_CATEGORY
    )
    filename = printable.strip()
    if not filename:
        msg = "the upload has no usable filename"
        raise InvalidUploadError(msg)
    if len(filename.encode()) > MAX_FILENAME_BYTES:
        msg = f"the filename is longer than {MAX_FILENAME_BYTES} bytes"
        raise InvalidUploadError(msg)
    return filename
