"""The ingestion worker: claims queued versions one at a time and takes each to a final status.

It runs inside the API process, as one task. Postgres is its queue, so a queued upload
survives a restart, and startup recovery re-queues whatever the previous process left
`processing`. That recovery is safe only because exactly one API replica runs.

Parsing and embedding are synchronous and slow, so they run on a dedicated thread; the event
loop keeps serving requests. A brief Ollama or Qdrant outage is retried in place; anything
else that goes wrong in the loop itself is logged, backed off and retried, never fatal.
"""

import asyncio
import contextvars
import functools
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Protocol

import structlog
from opentelemetry.trace import Status, StatusCode, format_trace_id

from doctrace.api.ingestion.failures import IngestionFailedError, failure_reason
from doctrace.engine.documents import IndexingError, ServiceUnavailableError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from uuid import UUID

    from opentelemetry.trace import Span, Tracer

    from doctrace.api.ingestion.jobs import IngestionJob, IngestionOutcome
    from doctrace.api.ingestion.uploads import UploadStore
    from doctrace.engine.ports.vector_index import VectorIndex

# Waits before each retry of a version whose Ollama or Qdrant call found the service down.
RETRY_DELAYS_SECONDS = (5, 30, 120)
FIRST_LOOP_BACKOFF_SECONDS = 1
MAX_LOOP_BACKOFF_SECONDS = 60

logger = structlog.get_logger(__name__)


class IngestionQueue(Protocol):
    """The document repository's ingestion side, as the worker uses it."""

    async def requeue_processing(self) -> int: ...
    async def indexed_version_ids(self) -> list[UUID]: ...
    async def claim_next(self) -> IngestionJob | None: ...
    async def complete(self, job: IngestionJob, outcome: IngestionOutcome) -> None: ...
    async def record_deleted_chunks(self, version_id: UUID, count: int) -> None: ...
    async def fail(self, version_id: UUID, reason: str) -> None: ...
    async def requeue(self, version_id: UUID) -> None: ...


class OutageOutlastedRetriesError(IngestionFailedError):
    """Ollama or Qdrant stayed unreachable through every retry."""

    def __init__(self, error: ServiceUnavailableError) -> None:
        retry_count = len(RETRY_DELAYS_SECONDS)
        super().__init__(f"service unavailable: {error} (retried {retry_count} times)")


class IngestionWorker:
    """Processes queued versions until cancelled; `wake()` tells it new work is queued."""

    def __init__(  # noqa: PLR0913 - the worker's collaborators, each injected for tests
        self,
        *,
        queue: IngestionQueue,
        run_pipeline: Callable[[IngestionJob, bytes], IngestionOutcome],
        uploads: UploadStore,
        vector_index: VectorIndex,
        tracer: Tracer,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._queue = queue
        self._run_pipeline = run_pipeline
        self._uploads = uploads
        self._vector_index = vector_index
        self._tracer = tracer
        self._sleep = sleep
        self._work_queued = asyncio.Event()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingestion")
        self._has_recovered = False
        self._collection_ready = False
        self._held_job: IngestionJob | None = None

    def wake(self) -> None:
        self._work_queued.set()

    async def run(self) -> None:
        """Recover, then process the queue forever; returns only by cancellation."""
        consecutive_failures = 0
        try:
            while True:
                try:
                    processed_a_version = await self._step()
                except Exception:
                    # The loop must outlive any error; the held version goes back to the queue.
                    logger.exception("ingestion_loop_failed")
                    await self._sleep(_loop_backoff_seconds(consecutive_failures))
                    consecutive_failures += 1
                    continue
                consecutive_failures = 0
                if not processed_a_version:
                    await self._wait_for_work()
        finally:
            # A running parse can't be interrupted; the next start re-queues its version.
            self._executor.shutdown(wait=False, cancel_futures=True)

    async def _step(self) -> bool:
        """Recover if not yet done, then process the next version; False when none is queued."""
        if not self._has_recovered:
            await self._recover()
            self._has_recovered = True
        await self._requeue_held_job()
        job = await self._queue.claim_next()
        if job is None:
            return False
        # Held until processed: if `_process` raises, the next step puts it back in the queue.
        self._held_job = job
        await self._process(job)
        self._held_job = None
        return True

    async def _recover(self) -> None:
        requeued_count = await self._queue.requeue_processing()
        removed_partial_count = await self._in_thread(self._uploads.remove_partials)
        logger.info(
            "ingestion_recovered",
            requeued_count=requeued_count,
            removed_partial_count=removed_partial_count,
        )
        await self._sweep_orphaned_points()

    async def _sweep_orphaned_points(self) -> None:
        """Delete the points of every version that isn't indexed; skipped if Qdrant is down."""
        with self._tracer.start_as_current_span("ingestion.sweep") as span:
            try:
                await self._prepare_collection()
                kept_version_ids = await self._queue.indexed_version_ids()
                deleted_count = await self._in_thread(
                    self._vector_index.delete_versions_except, kept_version_ids
                )
            except IndexingError as error:
                logger.warning("ingestion_sweep_skipped", error=str(error))
                return
            span.set_attribute("doctrace.deleted_count", deleted_count)
            logger.info("ingestion_swept", deleted_count=deleted_count)

    async def _prepare_collection(self) -> None:
        if not self._collection_ready:
            await self._in_thread(self._vector_index.ensure_collection)
            self._collection_ready = True

    async def _requeue_held_job(self) -> None:
        """Put back the version a failed iteration left claimed, so it is processed again.

        The queue re-queues only a version still `processing`, so one that a failed
        iteration had already completed or failed stays as it is.
        """
        if self._held_job is not None:
            await self._queue.requeue(self._held_job.version_id)
            self._held_job = None

    async def _process(self, job: IngestionJob) -> None:
        with self._tracer.start_as_current_span(
            "ingestion.run", attributes=_job_attributes(job)
        ) as span:
            try:
                outcome = await self._outcome_with_retries(job)
            except Exception as error:  # noqa: BLE001 - every processing error fails the version
                await self._fail_and_clean_up(job, error, span)
                return
            await self._cut_over(job, outcome)

    async def _outcome_with_retries(self, job: IngestionJob) -> IngestionOutcome:
        pdf = await self._in_thread(self._uploads.read, job.version_id)
        for retry_delay_seconds in RETRY_DELAYS_SECONDS:
            try:
                return await self._attempt(job, pdf)
            except ServiceUnavailableError as error:
                logger.warning(
                    "ingestion_service_unavailable",
                    version_id=str(job.version_id),
                    error=str(error),
                    retry_in_seconds=retry_delay_seconds,
                )
                await self._sleep(retry_delay_seconds)
        try:
            return await self._attempt(job, pdf)
        except ServiceUnavailableError as error:
            raise OutageOutlastedRetriesError(error) from error

    async def _attempt(self, job: IngestionJob, pdf: bytes) -> IngestionOutcome:
        await self._prepare_collection()
        return await self._in_thread(self._run_pipeline, job, pdf)

    async def _cut_over(self, job: IngestionJob, outcome: IngestionOutcome) -> None:
        with self._tracer.start_as_current_span("ingestion.cutover"):
            await self._queue.complete(job, outcome)
        await self._in_thread(self._uploads.remove, job.version_id)
        logger.info("ingestion_indexed", version_id=str(job.version_id))
        if job.previous_version_id is not None:
            await self._delete_previous_points(job.version_id, job.previous_version_id)

    async def _delete_previous_points(self, version_id: UUID, previous_version_id: UUID) -> None:
        """Remove the superseded version's points; on failure the next sweep removes them."""
        with self._tracer.start_as_current_span("ingestion.delete_previous") as span:
            try:
                deleted_count = await self._in_thread(
                    self._vector_index.delete_version, previous_version_id
                )
            except IndexingError as error:
                logger.warning("ingestion_previous_points_kept", error=str(error))
                return
            span.set_attribute("doctrace.deleted_count", deleted_count)
        await self._queue.record_deleted_chunks(version_id, deleted_count)

    async def _fail_and_clean_up(self, job: IngestionJob, error: Exception, span: Span) -> None:
        """Mark the version failed, then remove its file and any points it wrote."""
        trace_id = format_trace_id(span.get_span_context().trace_id)
        reason = failure_reason(error, trace_id)
        span.record_exception(error)
        span.set_status(Status(StatusCode.ERROR, reason))
        logger.warning(
            "ingestion_failed", version_id=str(job.version_id), reason=reason, exc_info=error
        )
        await self._queue.fail(job.version_id, reason)
        await self._in_thread(self._uploads.remove, job.version_id)
        try:
            await self._in_thread(self._vector_index.delete_version, job.version_id)
        except IndexingError as cleanup_error:
            logger.warning("ingestion_failed_points_kept", error=str(cleanup_error))

    async def _wait_for_work(self) -> None:
        await self._work_queued.wait()
        self._work_queued.clear()

    async def _in_thread[**P, T](
        self, function: Callable[P, T], *args: P.args, **kwargs: P.kwargs
    ) -> T:
        """Run on the worker's thread, carrying the current trace context along."""
        context = contextvars.copy_context()
        call_in_context = functools.partial(context.run, function, *args, **kwargs)
        return await asyncio.get_running_loop().run_in_executor(self._executor, call_in_context)


def _loop_backoff_seconds(consecutive_failures: int) -> int:
    doubling_backoff = FIRST_LOOP_BACKOFF_SECONDS * 2**consecutive_failures
    return min(doubling_backoff, MAX_LOOP_BACKOFF_SECONDS)


def _job_attributes(job: IngestionJob) -> dict[str, str | int]:
    return {
        "doctrace.document_id": str(job.document_id),
        "doctrace.version_id": str(job.version_id),
        "doctrace.version_number": job.version_number,
        "doctrace.filename": job.filename,
    }
