import hashlib
import unicodedata
import uuid
from io import BytesIO
from pathlib import Path

import pytest
from starlette.datastructures import Headers, UploadFile

from doctrace.api.ingestion.uploads import (
    InvalidUploadError,
    NotAPdfError,
    UploadMissingError,
    UploadStore,
    UploadTooLargeError,
    sanitize_filename,
)

PDF_BYTES = b"%PDF-1.7\n" + b"x" * 5_000
MAX_BYTES = 10_000


def _upload(
    content: bytes, filename: str = "report.pdf", content_type: str = "application/pdf"
) -> UploadFile:
    return UploadFile(
        BytesIO(content), filename=filename, headers=Headers({"content-type": content_type})
    )


@pytest.fixture
def store(tmp_path: Path) -> UploadStore:
    return UploadStore(tmp_path / "uploads", MAX_BYTES)


def _leftover_files(store_dir: Path) -> list[Path]:
    return list(store_dir.iterdir()) if store_dir.exists() else []


@pytest.mark.anyio
async def test_receive_hashes_and_counts(store: UploadStore, tmp_path: Path) -> None:
    stored = await store.receive(_upload(PDF_BYTES))

    assert stored.sha256 == hashlib.sha256(PDF_BYTES).hexdigest()
    assert stored.size_bytes == len(PDF_BYTES)
    assert stored.filename == "report.pdf"
    assert stored.temporary_path.parent == tmp_path / "uploads"
    assert stored.temporary_path.suffix == ".part"
    assert stored.temporary_path.read_bytes() == PDF_BYTES


@pytest.mark.anyio
async def test_wrong_content_type_is_not_a_pdf(store: UploadStore, tmp_path: Path) -> None:
    with pytest.raises(NotAPdfError):
        await store.receive(_upload(PDF_BYTES, content_type="text/plain"))

    assert _leftover_files(tmp_path / "uploads") == []


@pytest.mark.anyio
async def test_missing_magic_is_not_a_pdf(store: UploadStore, tmp_path: Path) -> None:
    with pytest.raises(NotAPdfError):
        await store.receive(_upload(b"<html>not a pdf</html>"))

    assert _leftover_files(tmp_path / "uploads") == []


@pytest.mark.anyio
async def test_read_failure_removes_partial_file(
    store: UploadStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upload = _upload(PDF_BYTES)

    async def disconnect(_size: int = -1) -> bytes:
        raise ConnectionResetError

    monkeypatch.setattr(upload, "read", disconnect)

    with pytest.raises(ConnectionResetError):
        await store.receive(upload)

    assert _leftover_files(tmp_path / "uploads") == []


@pytest.mark.anyio
async def test_over_cap_is_too_large(store: UploadStore, tmp_path: Path) -> None:
    with pytest.raises(UploadTooLargeError):
        await store.receive(_upload(b"%PDF-" + b"x" * MAX_BYTES))

    assert _leftover_files(tmp_path / "uploads") == []


@pytest.mark.anyio
async def test_exactly_cap_is_accepted(store: UploadStore) -> None:
    stored = await store.receive(_upload(b"%PDF-" + b"x" * (MAX_BYTES - 5)))

    assert stored.size_bytes == MAX_BYTES


@pytest.mark.anyio
async def test_empty_file_is_invalid(store: UploadStore, tmp_path: Path) -> None:
    with pytest.raises(InvalidUploadError):
        await store.receive(_upload(b""))

    assert _leftover_files(tmp_path / "uploads") == []


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("../../etc/passwd.pdf", "passwd.pdf"),
        ("C:\\x\\a.pdf", "a.pdf"),
        ("  re\x00port.pdf ", "report.pdf"),
        (unicodedata.normalize("NFD", "résumé.pdf"), unicodedata.normalize("NFC", "résumé.pdf")),
    ],
)
def test_filename_is_sanitized(raw: str, expected: str) -> None:
    assert sanitize_filename(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "\x00\x01", None, "a" * 252 + ".pdf", "dir/"])
def test_unusable_filename_is_invalid(raw: str | None) -> None:
    with pytest.raises(InvalidUploadError):
        sanitize_filename(raw)


@pytest.mark.anyio
async def test_promote_then_remove(store: UploadStore) -> None:
    stored = await store.receive(_upload(PDF_BYTES))
    version_id = uuid.uuid4()

    store.promote(stored, version_id)

    promoted = store.path_for(version_id)
    assert promoted.name == f"{version_id}.pdf"
    assert promoted.read_bytes() == PDF_BYTES
    assert not stored.temporary_path.exists()
    store.remove(version_id)
    assert not promoted.exists()
    store.remove(version_id)  # already gone: no error


@pytest.mark.anyio
async def test_remove_partials_counts(store: UploadStore) -> None:
    await store.receive(_upload(PDF_BYTES))
    await store.receive(_upload(PDF_BYTES))
    kept_version = uuid.uuid4()
    store.promote(await store.receive(_upload(PDF_BYTES)), kept_version)

    assert store.remove_partials() == 2
    assert store.path_for(kept_version).exists()


def test_remove_partials_without_directory_is_zero(store: UploadStore) -> None:
    assert store.remove_partials() == 0


@pytest.mark.anyio
async def test_read_returns_promoted_bytes(store: UploadStore) -> None:
    version_id = uuid.uuid4()
    store.promote(await store.receive(_upload(PDF_BYTES)), version_id)

    assert store.read(version_id) == PDF_BYTES


def test_read_missing_file_is_upload_missing(store: UploadStore) -> None:
    with pytest.raises(UploadMissingError, match="upload file missing"):
        store.read(uuid.uuid4())
