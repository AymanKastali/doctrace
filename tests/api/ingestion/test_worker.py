"""The ingestion worker on an in-memory queue, a scripted pipeline and a fake vector index."""

import asyncio
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID

import pytest
from fake_vector_index import FakeVectorIndex
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import NoOpTracer, Tracer

from doctrace.api.ingestion.jobs import IngestionJob, IngestionOutcome
from doctrace.api.ingestion.uploads import UploadStore
from doctrace.api.ingestion.worker import RETRY_DELAYS_SECONDS, IngestionWorker
from doctrace.engine.documents import (
    IndexingError,
    NoTextLayerError,
    ServiceUnavailableError,
)

pytestmark = pytest.mark.anyio

PDF = b"%PDF-1.7 test"
OUTCOME = IngestionOutcome(
    page_count=3,
    chunk_count=2,
    chunks_embedded=1,
    stage_durations_ms={"parse": 1.0, "normalize": 1.0, "chunk": 1.0, "embed": 1.0, "upsert": 1.0},
)
WAIT_TIMEOUT_SECONDS = 5


def _job(previous_version_id: UUID | None = None) -> IngestionJob:
    return IngestionJob(
        version_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        version_number=1,
        filename="guide.pdf",
        previous_version_id=previous_version_id,
    )


@dataclass
class FakeQueue:
    """The worker's view of the repository, in memory; `log` records every call in order."""

    log: list[str]
    queued: list[IngestionJob] = field(default_factory=list)
    indexed: list[UUID] = field(default_factory=list)
    processing_count: int = 0
    completed: list[UUID] = field(default_factory=list)
    failed: dict[UUID, str] = field(default_factory=dict)
    deleted_counts: dict[UUID, int] = field(default_factory=dict)
    complete_errors: list[Exception] = field(default_factory=list)
    _claimed: dict[UUID, IngestionJob] = field(default_factory=dict)

    async def requeue_processing(self) -> int:
        self.log.append("requeue_processing")
        return self.processing_count

    async def indexed_version_ids(self) -> list[UUID]:
        self.log.append("indexed_version_ids")
        return list(self.indexed)

    async def claim_next(self) -> IngestionJob | None:
        self.log.append("claim_next")
        if not self.queued:
            return None
        job = self.queued.pop(0)
        self._claimed[job.version_id] = job
        return job

    async def complete(self, job: IngestionJob, outcome: IngestionOutcome) -> None:  # noqa: ARG002 - the repository's signature
        self.log.append("complete")
        if self.complete_errors:
            raise self.complete_errors.pop(0)
        self.completed.append(job.version_id)

    async def record_deleted_chunks(self, version_id: UUID, count: int) -> None:
        self.log.append("record_deleted_chunks")
        self.deleted_counts[version_id] = count

    async def fail(self, version_id: UUID, reason: str) -> None:
        self.log.append("fail")
        self.failed[version_id] = reason

    async def requeue(self, version_id: UUID) -> None:
        self.log.append("requeue")
        self.queued.insert(0, self._claimed.pop(version_id))


@dataclass
class ScriptedPipeline:
    """Raises the scripted errors in order, then returns `OUTCOME`."""

    errors: list[Exception] = field(default_factory=list)
    runs: list[UUID] = field(default_factory=list)

    def __call__(self, job: IngestionJob, pdf: bytes) -> IngestionOutcome:
        assert pdf == PDF
        self.runs.append(job.version_id)
        if self.errors:
            raise self.errors.pop(0)
        return OUTCOME


@dataclass
class LoggingIndex(FakeVectorIndex):
    log: list[str] = field(default_factory=list)
    delete_version_error: Exception | None = None
    ensure_errors: list[Exception] = field(default_factory=list)

    def ensure_collection(self) -> None:
        self.log.append("ensure_collection")
        if self.ensure_errors:
            raise self.ensure_errors.pop(0)

    def __post_init__(self) -> None:
        super().__init__()

    def delete_version(self, version_id: UUID) -> int:
        self.log.append("delete_version")
        if self.delete_version_error is not None:
            raise self.delete_version_error
        return super().delete_version(version_id) or 4

    def delete_versions_except(self, kept_version_ids: object) -> int:
        self.log.append("delete_versions_except")
        return super().delete_versions_except(kept_version_ids)  # ty: ignore[invalid-argument-type]


@dataclass
class Harness:
    log: list[str]
    queue: FakeQueue
    pipeline: ScriptedPipeline
    index: LoggingIndex
    uploads: UploadStore
    sleeps: list[float]

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        await asyncio.sleep(0)

    def enqueue(self, job: IngestionJob) -> IngestionJob:
        self.uploads.path_for(job.version_id).parent.mkdir(parents=True, exist_ok=True)
        self.uploads.path_for(job.version_id).write_bytes(PDF)
        self.queue.queued.append(job)
        return job

    def worker(self, tracer: Tracer | None = None) -> IngestionWorker:
        return IngestionWorker(
            queue=self.queue,
            run_pipeline=self.pipeline,
            uploads=self.uploads,
            vector_index=self.index,
            tracer=tracer or NoOpTracer(),
            sleep=self.sleep,
        )


@pytest.fixture
def harness(tmp_path: Path) -> Harness:
    log: list[str] = []
    return Harness(
        log=log,
        queue=FakeQueue(log=log),
        pipeline=ScriptedPipeline(),
        index=LoggingIndex(log=log),
        uploads=UploadStore(tmp_path / "uploads", 10_000),
        sleeps=[],
    )


async def _wait_until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(WAIT_TIMEOUT_SECONDS):
        while not condition():  # noqa: ASYNC110 - the fakes record calls; they have no events
            await asyncio.sleep(0.001)


async def _run_until(worker: IngestionWorker, condition: Callable[[], bool]) -> None:
    """Run the worker until `condition` holds, then stop it."""
    task = asyncio.create_task(worker.run())
    try:
        await _wait_until(condition)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def test_startup_recovery_requeues_and_sweeps_before_claiming(
    harness: Harness,
) -> None:
    harness.uploads.path_for(uuid.uuid4()).parent.mkdir(parents=True)
    partial = harness.uploads.path_for(uuid.uuid4()).with_suffix(".part")
    partial.write_bytes(b"half")
    kept_version = uuid.uuid4()
    harness.queue.indexed.append(kept_version)

    await _run_until(harness.worker(), lambda: "claim_next" in harness.log)

    assert harness.log[:5] == [
        "requeue_processing",
        "ensure_collection",
        "indexed_version_ids",
        "delete_versions_except",
        "claim_next",
    ]
    assert not partial.exists()


async def test_sweep_skipped_when_qdrant_down(harness: Harness) -> None:
    harness.index.ensure_errors.append(ServiceUnavailableError("qdrant down"))
    job = harness.enqueue(_job())

    await _run_until(harness.worker(), lambda: job.version_id in harness.queue.completed)

    assert "delete_versions_except" not in harness.log
    assert harness.log.count("ensure_collection") == 2
    assert harness.log.index("ensure_collection", 2) < harness.log.index("complete")


async def test_collection_ensured_once_when_sweep_succeeds(harness: Harness) -> None:
    first, second = harness.enqueue(_job()), harness.enqueue(_job())

    await _run_until(
        harness.worker(),
        lambda: {first.version_id, second.version_id} <= set(harness.queue.completed),
    )

    assert harness.log.count("ensure_collection") == 1


async def test_success_cuts_over_then_deletes_previous_then_removes_file(
    harness: Harness,
) -> None:
    job = harness.enqueue(_job(previous_version_id=uuid.uuid4()))

    await _run_until(harness.worker(), lambda: job.version_id in harness.queue.deleted_counts)

    after_claim = harness.log[harness.log.index("claim_next") :]
    assert after_claim[:4] == ["claim_next", "complete", "delete_version", "record_deleted_chunks"]
    assert harness.queue.deleted_counts[job.version_id] == 4
    assert not harness.uploads.path_for(job.version_id).exists()


async def test_first_version_deletes_nothing(harness: Harness) -> None:
    job = harness.enqueue(_job())

    await _run_until(
        harness.worker(), lambda: not harness.uploads.path_for(job.version_id).exists()
    )

    assert job.version_id in harness.queue.completed

    assert "delete_version" not in harness.log
    assert not harness.uploads.path_for(job.version_id).exists()


async def test_delete_previous_failure_keeps_indexed(harness: Harness) -> None:
    harness.index.delete_version_error = IndexingError("qdrant delete version failed")
    job = harness.enqueue(_job(previous_version_id=uuid.uuid4()))
    second = harness.enqueue(_job())

    await _run_until(harness.worker(), lambda: second.version_id in harness.queue.completed)

    assert job.version_id in harness.queue.completed
    assert harness.queue.failed == {}
    assert job.version_id not in harness.queue.deleted_counts


async def test_processing_error_fails_with_reason_and_cleans_up(harness: Harness) -> None:
    harness.pipeline.errors.append(NoTextLayerError())
    job = harness.enqueue(_job())

    await _run_until(harness.worker(), lambda: "delete_version" in harness.log)

    assert harness.queue.failed[job.version_id] == (
        "no text layer (scanned PDFs are not supported)"
    )
    assert "delete_version" in harness.log
    assert not harness.uploads.path_for(job.version_id).exists()
    assert harness.queue.completed == []


async def test_missing_file_fails_with_upload_file_missing(harness: Harness) -> None:
    job = _job()
    harness.queue.queued.append(job)

    await _run_until(harness.worker(), lambda: job.version_id in harness.queue.failed)

    assert harness.queue.failed[job.version_id] == "upload file missing"
    assert harness.pipeline.runs == []


async def test_outage_retried_then_succeeds(harness: Harness) -> None:
    harness.pipeline.errors.extend(
        [ServiceUnavailableError("ollama down"), ServiceUnavailableError("ollama down")]
    )
    job = harness.enqueue(_job())

    await _run_until(harness.worker(), lambda: job.version_id in harness.queue.completed)

    assert harness.sleeps == [5, 30]
    assert harness.pipeline.runs == [job.version_id] * 3


async def test_outage_exhausted_fails(harness: Harness) -> None:
    harness.pipeline.errors.extend([ServiceUnavailableError("ollama down")] * 4)
    job = harness.enqueue(_job())

    await _run_until(harness.worker(), lambda: job.version_id in harness.queue.failed)

    assert harness.sleeps == list(RETRY_DELAYS_SECONDS)
    assert harness.queue.failed[job.version_id] == (
        "service unavailable: ollama down (retried 3 times)"
    )


async def test_cutover_error_requeues_and_loop_continues(harness: Harness) -> None:
    harness.queue.complete_errors.append(ConnectionError("postgres gone"))
    job = harness.enqueue(_job())

    await _run_until(harness.worker(), lambda: job.version_id in harness.queue.completed)

    assert "requeue" in harness.log
    assert harness.sleeps == [1]
    assert harness.pipeline.runs == [job.version_id, job.version_id]


async def test_loop_backoff_grows_and_caps(harness: Harness) -> None:
    failures = [ConnectionError("postgres gone")] * 8
    harness.queue.complete_errors.extend(failures)
    job = harness.enqueue(_job())

    await _run_until(harness.worker(), lambda: job.version_id in harness.queue.completed)

    assert harness.sleeps == [1, 2, 4, 8, 16, 32, 60, 60]


async def test_wake_starts_waiting_worker(harness: Harness) -> None:
    worker = harness.worker()
    task = asyncio.create_task(worker.run())
    try:
        await _wait_until(lambda: "claim_next" in harness.log)
        job = harness.enqueue(_job())
        worker.wake()
        await _wait_until(lambda: job.version_id in harness.queue.completed)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def test_unexpected_error_reason_has_trace_id(harness: Harness) -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    harness.pipeline.errors.append(RuntimeError("secret internals"))
    job = harness.enqueue(_job())

    await _run_until(
        harness.worker(provider.get_tracer(__name__)),
        lambda: job.version_id in harness.queue.failed,
    )

    reason = harness.queue.failed[job.version_id]
    assert re.fullmatch(r"unexpected error \(trace [0-9a-f]{32}\)", reason)
    assert "secret" not in reason
    (run_span,) = [span for span in exporter.get_finished_spans() if span.name == "ingestion.run"]
    assert reason.endswith(f"{run_span.context.trace_id:032x})")


async def test_run_span_has_version_attributes(harness: Harness) -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    job = harness.enqueue(_job(previous_version_id=uuid.uuid4()))

    await _run_until(
        harness.worker(provider.get_tracer(__name__)),
        lambda: job.version_id in harness.queue.deleted_counts,
    )

    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert {
        "ingestion.sweep",
        "ingestion.run",
        "ingestion.cutover",
        "ingestion.delete_previous",
    } <= set(spans)
    run_attributes = spans["ingestion.run"].attributes or {}
    assert run_attributes["doctrace.version_id"] == str(job.version_id)
    assert run_attributes["doctrace.document_id"] == str(job.document_id)
    assert run_attributes["doctrace.version_number"] == 1
    assert run_attributes["doctrace.filename"] == "guide.pdf"
    cutover_parent = spans["ingestion.cutover"].parent
    assert cutover_parent is not None
    assert cutover_parent.span_id == spans["ingestion.run"].context.span_id
