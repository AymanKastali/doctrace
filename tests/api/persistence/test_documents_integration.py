"""DocumentRepository against a migrated throwaway database; tables are emptied after each test."""

import asyncio
import uuid
from collections.abc import AsyncIterator

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from doctrace.api.ingestion.jobs import IngestionJob, IngestionOutcome, NewVersion
from doctrace.api.persistence.documents import (
    DocumentBusyError,
    DocumentNotFoundError,
    DocumentRepository,
)
from doctrace.api.version_status import VersionStatus

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

HASH_X = "a" * 64
HASH_Y = "b" * 64
HASH_Z = "c" * 64
OUTCOME = IngestionOutcome(
    page_count=3,
    chunk_count=7,
    chunks_embedded=5,
    stage_durations_ms={"parse": 1.0, "normalize": 2.0, "chunk": 3.0, "embed": 4.0, "upsert": 5.0},
)


@pytest.fixture
async def engine(migrated_engine: Engine) -> AsyncIterator[AsyncEngine]:
    async_engine = create_async_engine(migrated_engine.url)
    yield async_engine
    async with async_engine.begin() as connection:
        await connection.execute(text("TRUNCATE documents CASCADE"))
    await async_engine.dispose()


@pytest.fixture
def repository(engine: AsyncEngine) -> DocumentRepository:
    return DocumentRepository(engine)


def _new_version(version_id: uuid.UUID, filename: str, sha256: str) -> NewVersion:
    return NewVersion(version_id=version_id, filename=filename, sha256=sha256, size_bytes=10)


async def _register(
    repository: DocumentRepository, filename: str = "guide.pdf", sha256: str = HASH_X
) -> uuid.UUID:
    upload = await repository.register_upload(_new_version(uuid.uuid7(), filename, sha256))
    return upload.version.id


async def _claim(repository: DocumentRepository) -> IngestionJob:
    job = await repository.claim_next()
    assert job is not None
    return job


async def _status(repository: DocumentRepository, version_id: uuid.UUID) -> VersionStatus:
    documents = await repository.list_documents()
    for document in documents:
        detail = await repository.get_document(document.id)
        assert detail is not None
        for version in detail.versions:
            if version.id == version_id:
                return version.status
    raise AssertionError(version_id)


async def test_new_file_creates_document_and_version_1(repository: DocumentRepository) -> None:
    version_id = uuid.uuid7()

    upload = await repository.register_upload(_new_version(version_id, "guide.pdf", HASH_X))

    assert upload.duplicate is False
    assert upload.version.id == version_id
    assert upload.version.version_number == 1
    assert upload.version.status is VersionStatus.QUEUED
    assert upload.document.filename == "guide.pdf"
    assert upload.document.latest_version == upload.version
    assert upload.document.indexed_version_id is None


async def test_same_hash_is_duplicate_even_with_other_filename(
    repository: DocumentRepository,
) -> None:
    first = await repository.register_upload(_new_version(uuid.uuid7(), "guide.pdf", HASH_X))

    second = await repository.register_upload(_new_version(uuid.uuid7(), "renamed.pdf", HASH_X))

    assert second.duplicate is True
    assert second.version.id == first.version.id
    assert second.document.filename == "guide.pdf"
    assert len(await repository.list_documents()) == 1


async def test_new_hash_same_filename_is_next_version(repository: DocumentRepository) -> None:
    first = await repository.register_upload(_new_version(uuid.uuid7(), "guide.pdf", HASH_X))

    second = await repository.register_upload(_new_version(uuid.uuid7(), "guide.pdf", HASH_Y))

    assert second.duplicate is False
    assert second.document.id == first.document.id
    assert second.version.version_number == 2


async def test_failed_hash_can_be_uploaded_again(repository: DocumentRepository) -> None:
    failed_id = await _register(repository)
    await repository.fail(failed_id, "no text layer")

    retry = await repository.register_upload(_new_version(uuid.uuid7(), "guide.pdf", HASH_X))

    assert retry.duplicate is False
    assert retry.version.version_number == 2


async def test_concurrent_identical_uploads_create_one_version(
    repository: DocumentRepository,
) -> None:
    uploads = await asyncio.gather(
        repository.register_upload(_new_version(uuid.uuid7(), "a.pdf", HASH_X)),
        repository.register_upload(_new_version(uuid.uuid7(), "b.pdf", HASH_X)),
    )

    assert sorted(upload.duplicate for upload in uploads) == [False, True]
    assert uploads[0].version.id == uploads[1].version.id
    assert len(await repository.list_documents()) == 1


async def test_claim_is_fifo_and_skips_locked(repository: DocumentRepository) -> None:
    first_id = await _register(repository, "a.pdf", HASH_X)
    second_id = await _register(repository, "b.pdf", HASH_Y)

    jobs = await asyncio.gather(repository.claim_next(), repository.claim_next())

    claimed_ids = {job.version_id for job in jobs if job is not None}
    assert claimed_ids == {first_id, second_id}
    assert await _status(repository, first_id) is VersionStatus.PROCESSING


async def test_claim_order_is_upload_order(repository: DocumentRepository) -> None:
    first_id = await _register(repository, "a.pdf", HASH_X)
    await _register(repository, "b.pdf", HASH_Y)

    job = await _claim(repository)

    assert job.version_id == first_id
    assert job.filename == "a.pdf"
    assert job.previous_version_id is None


async def test_claim_returns_none_when_empty(repository: DocumentRepository) -> None:
    assert await repository.claim_next() is None


async def test_complete_cuts_over(repository: DocumentRepository) -> None:
    v1 = await _register(repository, sha256=HASH_X)
    await repository.complete(await _claim(repository), OUTCOME)
    v2 = await _register(repository, sha256=HASH_Y)
    job = await _claim(repository)

    await repository.complete(job, OUTCOME)
    await repository.record_deleted_chunks(v2, 7)

    assert job.previous_version_id == v1
    detail = await repository.get_document(job.document_id)
    assert detail is not None
    newest, oldest = detail.versions
    assert (newest.id, newest.status, oldest.status) == (
        v2,
        VersionStatus.INDEXED,
        VersionStatus.SUPERSEDED,
    )
    assert (newest.page_count, newest.chunk_count, newest.chunks_embedded) == (3, 7, 5)
    assert newest.chunks_deleted == 7
    assert newest.stage_durations_ms == OUTCOME.stage_durations_ms
    assert newest.finished_at is not None
    assert detail.indexed_version_id == v2
    assert await repository.indexed_version_ids() == [v2]


async def test_previous_version_is_read_at_claim_time(repository: DocumentRepository) -> None:
    await _register(repository, sha256=HASH_X)
    await repository.complete(await _claim(repository), OUTCOME)
    v2 = await _register(repository, sha256=HASH_Y)
    await _register(repository, sha256=HASH_Z)

    await repository.complete(await _claim(repository), OUTCOME)
    v3_job = await _claim(repository)

    assert v3_job.previous_version_id == v2


async def test_fail_sets_reason(repository: DocumentRepository) -> None:
    version_id = await _register(repository)
    await _claim(repository)

    await repository.fail(version_id, "no text layer (scanned PDFs are not supported)")

    documents = await repository.list_documents()
    assert documents[0].latest_version.status is VersionStatus.FAILED
    assert documents[0].latest_version.failure_reason == (
        "no text layer (scanned PDFs are not supported)"
    )
    assert documents[0].latest_version.finished_at is not None


async def test_requeue_processing_counts(repository: DocumentRepository) -> None:
    first_id = await _register(repository, "a.pdf", HASH_X)
    await _register(repository, "b.pdf", HASH_Y)
    await _claim(repository)

    assert await repository.requeue_processing() == 1
    assert await _status(repository, first_id) is VersionStatus.QUEUED
    assert (await _claim(repository)).version_id == first_id


async def test_requeue_one_version(repository: DocumentRepository) -> None:
    version_id = await _register(repository)
    await _claim(repository)

    await repository.requeue(version_id)

    assert await _status(repository, version_id) is VersionStatus.QUEUED


async def test_delete_busy_raises(repository: DocumentRepository) -> None:
    await _register(repository)
    job = await _claim(repository)

    with pytest.raises(DocumentBusyError):
        await repository.delete_document(job.document_id)


async def test_delete_returns_queued_ids_and_cascades(repository: DocumentRepository) -> None:
    await _register(repository, sha256=HASH_X)
    job = await _claim(repository)
    await repository.complete(job, OUTCOME)
    queued_id = await _register(repository, sha256=HASH_Y)

    assert await repository.delete_document(job.document_id) == [queued_id]
    assert await repository.get_document(job.document_id) is None
    assert await repository.list_documents() == []


async def test_delete_missing_raises(repository: DocumentRepository) -> None:
    with pytest.raises(DocumentNotFoundError):
        await repository.delete_document(uuid.uuid4())


async def test_get_document_lists_versions_newest_first(repository: DocumentRepository) -> None:
    v1 = await _register(repository, sha256=HASH_X)
    v2 = await _register(repository, sha256=HASH_Y)

    documents = await repository.list_documents()
    detail = await repository.get_document(documents[0].id)

    assert detail is not None
    assert [version.id for version in detail.versions] == [v2, v1]
    assert detail.latest_version.id == v2


async def test_list_documents_newest_first(repository: DocumentRepository) -> None:
    await _register(repository, "old.pdf", HASH_X)
    await _register(repository, "new.pdf", HASH_Y)

    documents = await repository.list_documents()

    assert [document.filename for document in documents] == ["new.pdf", "old.pdf"]


async def test_get_missing_document_is_none(repository: DocumentRepository) -> None:
    assert await repository.get_document(uuid.uuid4()) is None
