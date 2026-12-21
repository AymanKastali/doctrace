# Ingestion API Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Project overrides (CLAUDE.md wins over the skills):** make **no commits** while developing. There are no per-task commit steps. Load the `clean-code` skill before writing production code (`src/`). No per-task review: when all tasks are done, run `/clean-code:review <changed files> --fix` until the verdict is `approve`, then `make check`, then present for the author's review. Commits, push and PR happen only after approval (see "After approval").

**Goal:** `POST/GET/DELETE /documents` accept a PDF, dedup it, run parse → normalize → chunk → index in a durable in-process background worker with retries and crash recovery, cut over versions atomically, and expose every count and timing.

**Architecture:** Postgres `document_versions` rows are the job queue (`FOR UPDATE SKIP LOCKED`). One `IngestionWorker` coroutine, owned by the API lifespan, runs the synchronous `IngestionPipeline` in a single-thread executor. `DocumentService` sits between the routes and the `DocumentRepository` (the only SQLAlchemy code), `UploadStore` (files on disk) and the `VectorIndex` port. Pydantic schemas in a leaf package (`doctrace.api.schemas`) are shared by persistence, the worker and the routes, so no import cycles.

**Tech Stack (verified 2026-12-21 against the lock):** FastAPI 0.168.3 on Starlette 1.11.2. Checked in its `formparsers.py`: file parts spool to a `SpooledTemporaryFile` with **no size limit** (`max_part_size` applies to non-file fields only), so the cap needs an ASGI body guard. `python-multipart==0.0.37` (already locked transitively; becomes a direct pin). Python 3.14 `uuid.uuid7()`. qdrant-client 1.20.1. Context7: a delete-by-filter with `must_not` + `MatchAny` works on the UUID `version_id` index; facets were rejected (approximate and paginated). `anyio` (a Starlette dependency) for async file I/O.

**Spec:** [`docs/superpowers/specs/2026-12-21-ingestion-api-design.md`](../specs/2026-12-21-ingestion-api-design.md)

## Global Constraints

- Pins via `uv add --optional api "doctrace[engine]" python-multipart==0.0.37`; never hand-edit `uv.lock`.
- SQLAlchemy only under `doctrace.api.persistence`; `qdrant_client` only under `engine.adapters.qdrant`; `ollama` only under `engine.adapters.ollama` (existing contracts; `make imports` must pass).
- New settings, exact defaults: `DOCTRACE_UPLOAD_DIR=data/uploads`, `DOCTRACE_MAX_UPLOAD_BYTES=52428800`. `.env` stays key-for-key with `.env.example`; `data/` is git-ignored.
- Status codes: upload `202` + `Location: /documents/{id}` (new) / `200` (duplicate) / `413` / `415` / `422`; `GET /documents/{id}` `404`; `DELETE` `204` / `404` / `409`.
- Failure reasons, verbatim: `no text layer (scanned PDFs are not supported)`, `upload file missing`, `service unavailable: <message> (retried 3 times)`, `unexpected error (trace <32-hex trace id>)`; any other `DocumentProcessingError` → `str(error)`.
- Outage retry: first attempt plus retries after `RETRY_DELAYS_SECONDS = (5, 30, 120)`. Loop backoff after a worker-iteration error: `1, 2, 4, …` seconds, capped at `60`.
- Spans: `ingestion.run` (root per version; attributes `doctrace.document_id`, `doctrace.version_id`, `doctrace.version_number`, `doctrace.filename`), `ingestion.cutover`, `ingestion.delete_previous`, `ingestion.sweep`; existing stage spans become children of `ingestion.run`.
- `stage_durations_ms` keys exactly: `parse`, `normalize`, `chunk`, `embed`, `upsert`.
- Logs, errors and span attributes never contain document text.
- Exactly one API replica (compose comment); startup recovery relies on it.

## Review Focus

1. **Body larger than the cap with a lying or missing `Content-Length`** (chunked transfer): `413` before the spool grows past cap + overhead. Test in Task 3 (`test_body_over_limit_without_content_length_is_413`).
2. **A filename that is a path** (`../../etc/passwd.pdf`, `C:\\x\\a.pdf`) or only whitespace/control characters: stored as `passwd.pdf` / `a.pdf`, or `422`. Test in Task 3 (`test_filename_is_sanitized`, parametrized).
3. **The same file uploaded twice concurrently**: one version, the loser answers `duplicate: true`, and the winner's file survives. Test in Task 4 (`test_concurrent_identical_uploads_create_one_version`, integration).
4. **A new upload of a document while its earlier version is still queued**: both are processed in order, and v3 indexes against v2. Test in Task 6 (`test_previous_version_is_read_at_claim_time`).
5. **Process killed mid-run** (a `processing` row and partial points): after restart the version is re-queued, its partial points are swept, and it finishes `indexed`. Test in Task 6 (`test_startup_recovery_requeues_and_sweeps_before_claiming`), plus Task 8's restart check.

---

### Task 1: Dependencies, settings, container

**Files:**
- Modify: `pyproject.toml` (via `uv add`), `src/doctrace/api/settings.py`, `.env.example`, `.env`, `.gitignore`, `Dockerfile`, `compose.yaml`
- Test: `tests/api/test_settings.py`

**Interfaces:**
- Produces: `ApiSettings.upload_dir: Path = Path("data/uploads")`, `ApiSettings.max_upload_bytes: PositiveInt = 52_428_800`.

- [ ] **Step 1:** `uv add --optional api "doctrace[engine]" python-multipart==0.0.37`. Expected: `uv run python -c "import docling, multipart"` succeeds.
- [ ] **Step 2: Failing test** `test_upload_defaults`: `ApiSettings(_env_file=None, qdrant_api_key="k", postgres_password="p")` has `upload_dir == Path("data/uploads")` and `max_upload_bytes == 52_428_800`. Run `uv run pytest tests/api/test_settings.py -v` → FAIL.
- [ ] **Step 3:** Add both fields. Add both variables to `.env.example` (commented, under a new `# --- Ingestion ---` heading) and `.env`; add `data/` to `.gitignore`. Run the test → PASS.
- [ ] **Step 4: Container.**
  - `Dockerfile` runtime stage: `RUN mkdir -p /var/lib/doctrace/uploads /var/lib/doctrace/models && chown -R 10001:10001 /var/lib/doctrace`, before `USER`.
  - `compose.yaml`:
    - new one-shot `models-init` (`<<: [*api-build, *hardening]`, `restart: "no"`, `command: [python, -m, doctrace.engine.adapters.docling.download]`, env `DOCTRACE_MODELS_DIR=/var/lib/doctrace/models`, `HOME=/tmp`, volume `doctrace_models:/var/lib/doctrace/models`);
    - `api`: `depends_on` it with `service_completed_successfully`; `doctrace_models:/var/lib/doctrace/models:ro` and `uploads:/var/lib/doctrace/uploads`; env `DOCTRACE_MODELS_DIR`, `DOCTRACE_UPLOAD_DIR=/var/lib/doctrace/uploads`, `DOCTRACE_MAX_UPLOAD_BYTES`, `DOCTRACE_EMBEDDING_MODEL`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HOME=/tmp`;
    - a comment that the API must run as exactly one replica (startup recovery);
    - volumes `doctrace_models` and `uploads`.
- [ ] **Step 5:** `make up` from a fresh state, then run `docker --context default compose run --rm models-init` a second time. Expected: all services healthy, and the second run exits 0 without re-downloading (fast; log says ready).

---

### Task 2: Engine additions — outage error, sweep delete, adapter factories

**Files:**
- Modify: `src/doctrace/engine/documents.py`, `src/doctrace/engine/ports/vector_index.py`, `src/doctrace/engine/adapters/qdrant/index.py`, `src/doctrace/engine/adapters/ollama/embedder.py`, `tests/engine/fake_vector_index.py`
- Test: `tests/engine/adapters/test_qdrant_index.py`, `tests/engine/adapters/test_ollama_embedder.py`

**Interfaces:**
- Produces:
  - `class ServiceUnavailableError(IndexingError)` in `engine/documents.py`.
  - `VectorIndex.delete_versions_except(kept_version_ids: Collection[UUID]) -> int`, also on `FakeVectorIndex`.
  - `open_qdrant_index(settings: IndexingSettings) -> AbstractContextManager[QdrantVectorIndex]` in `adapters/qdrant/index.py`; it closes the client on exit.
  - `open_ollama_embedder(settings: IndexingSettings) -> AbstractContextManager[OllamaEmbedder]` in `adapters/ollama/embedder.py`.

- [ ] **Step 1: Failing tests.**
  - `test_qdrant_unreachable_is_service_unavailable`: rework the existing closed-port test (`test_qdrant_errors_become_indexing_errors`) to assert `ServiceUnavailableError`.
  - `test_qdrant_http_error_is_not_service_unavailable`: a client stub whose call raises `UnexpectedResponse` → `IndexingError`, and `not isinstance(..., ServiceUnavailableError)`.
  - `test_ollama_connection_error_is_service_unavailable`: `ConnectionError` and `httpx.ConnectError` → `ServiceUnavailableError`.
  - `test_ollama_response_error_is_not_service_unavailable`: `ollama.ResponseError` → plain `IndexingError`.
  - Integration `test_delete_versions_except_keeps_only_listed`: three versions; keep `[v1]` → returns the point count of v2 + v3, and only v1's points remain.
  - Integration `test_delete_versions_except_nothing_kept_empties_collection`.
- [ ] **Step 2:** `uv run pytest tests/engine/adapters -v` → new unit tests FAIL.
- [ ] **Step 3: Implement.** Qdrant: `ResponseHandlingException` → `ServiceUnavailableError`, other `ApiException` → `IndexingError` (same message format). Ollama: `ConnectionError`, `httpx.TransportError` → `ServiceUnavailableError`; `ResponseError`, `RequestError` → `IndexingError`. Generalize `_delete` to take a `models.Filter`. Kept ids → `Filter(must_not=[FieldCondition(key="version_id", match=MatchAny(any=[str ids]))])`; no kept ids → `Filter()`. Factories build the clients exactly as the integration fixtures do.
- [ ] **Step 4:** `uv run pytest tests/engine -v` and `make test-integration` (with `make up`) → PASS.

---

### Task 3: Uploads — body limit and UploadStore

**Files:**
- Create: `src/doctrace/api/ingestion/__init__.py`, `src/doctrace/api/ingestion/body_limit.py`, `src/doctrace/api/ingestion/uploads.py`
- Test: `tests/api/ingestion/test_body_limit.py`, `tests/api/ingestion/test_uploads.py`

**Interfaces:**
- Produces:
  - `class BodyLimitMiddleware` (pure ASGI): `__init__(self, app: ASGIApp, path: str, max_body_bytes: int)`; applies to `POST` on `path` only. `MULTIPART_OVERHEAD_BYTES = 65_536`; the app installs it with `max_body_bytes = max_upload_bytes + MULTIPART_OVERHEAD_BYTES`.
  - `class StoredUpload(FrozenModel)`: `temporary_path: Path`, `filename: str`, `sha256: str`, `size_bytes: int`.
  - `class UploadStore`: `__init__(self, directory: Path, max_bytes: int)`; `async receive(self, file: UploadFile) -> StoredUpload`; `promote(self, upload: StoredUpload, version_id: UUID) -> Path` (rename to `<version_id>.pdf`); `path_for(self, version_id: UUID) -> Path`; `remove(self, version_id: UUID) -> None` (missing is fine); `discard(self, upload: StoredUpload) -> None`; `remove_partials(self) -> int`. It creates the directory if missing.
  - Errors (in `uploads.py`): `class UploadRejectedError(Exception)` with subclasses `NotAPdfError`, `UploadTooLargeError`, `InvalidUploadError`.
  - `sanitize_filename(raw: str | None) -> str` raises `InvalidUploadError`.

- [ ] **Step 1: Failing tests.**
  - `test_content_length_over_limit_is_413_without_reading`: the downstream app is never called.
  - `test_body_over_limit_without_content_length_is_413`: a chunked body over the limit → `413`.
  - `test_other_paths_and_methods_are_not_limited`.
  - `test_receive_hashes_and_counts`: sha256 hex and size match the input; the file is `*.part` under the directory.
  - `test_wrong_content_type_is_not_a_pdf`: `text/plain` → `NotAPdfError`.
  - `test_missing_magic_is_not_a_pdf`: `application/pdf` without `%PDF-` → `NotAPdfError`, temp file removed.
  - `test_over_cap_is_too_large`: `max_bytes + 1` bytes → `UploadTooLargeError`, temp file removed.
  - `test_empty_file_is_invalid`.
  - `test_filename_is_sanitized` (parametrized): `"../../etc/passwd.pdf"` → `"passwd.pdf"`; `"C:\\x\\a.pdf"` → `"a.pdf"`; `"  re\x00port.pdf "` → `"report.pdf"`; NFD `"é"` → NFC; `""`, `"   "`, `None`, 256-byte names → `InvalidUploadError`.
  - `test_promote_then_remove`; `test_remove_partials_counts`.
- [ ] **Step 2:** `uv run pytest tests/api/ingestion -v` → FAIL.
- [ ] **Step 3: Implement.** `receive`: check the content type first, then stream `await file.read(1 MiB)` into `anyio.open_file(<uuid4>.part, "wb")`, hashing and counting. Abort past `max_bytes`, check `%PDF-` on the first bytes, and remove the temp file on any rejection. The middleware raises an internal exception from the wrapped `receive` and turns it into a `413` JSON `{"detail": "upload exceeds <max_upload_bytes> bytes"}` if no response has started.
- [ ] **Step 4:** run again → PASS.

---

### Task 4: Schemas and DocumentRepository

**Files:**
- Create: `src/doctrace/api/schemas/__init__.py`, `src/doctrace/api/schemas/documents.py`, `src/doctrace/api/persistence/documents.py`
- Test: `tests/api/persistence/test_documents_integration.py` (`@pytest.mark.integration`; async engine on the session's throwaway DB, created from the `migrated_engine` fixture's URL with the psycopg async driver)

**Interfaces:**
- Produces (schemas):
  - `VersionView`, `DocumentView`, `DocumentDetail`, `UploadResponse`: fields exactly as spec "API".
  - `IngestionJob(FrozenModel)`: `version_id`, `document_id`, `version_number: int`, `filename: str`, `previous_version_id: UUID | None`.
  - `IngestionOutcome(FrozenModel)`: `page_count: int`, `chunk_count: int`, `chunks_embedded: int`, `stage_durations_ms: dict[str, float]`.
- Produces (`DocumentRepository(engine: AsyncEngine)`), all async:
  - `register_upload(version_id: UUID, filename: str, sha256: str, size_bytes: int) -> tuple[DocumentView, VersionView, bool]`: the bool is `duplicate`. Dedup and versioning follow spec decision 6, races included (`ON CONFLICT` on filename; `IntegrityError` on `uq_document_versions_live_sha256` → re-read as duplicate).
  - `claim_next() -> IngestionJob | None` (the `SKIP LOCKED` statement from spec decision 1; `previous_version_id` = the document's `indexed` version at claim).
  - `requeue(version_id: UUID) -> None`; `requeue_processing() -> int`.
  - `complete(job: IngestionJob, outcome: IngestionOutcome) -> None`: the cutover transaction.
  - `record_deleted_chunks(version_id: UUID, count: int) -> None`.
  - `fail(version_id: UUID, reason: str) -> None`: sets `failed`, `failure_reason`, `finished_at`.
  - `indexed_version_ids() -> list[UUID]`.
  - `list_documents() -> list[DocumentView]`, newest first; `get_document(document_id: UUID) -> DocumentDetail | None`.
  - `delete_document(document_id: UUID) -> list[UUID]`: returns the ids of the queued versions deleted, so their files can be removed. Raises `DocumentNotFoundError` / `DocumentBusyError` (defined in this module) as spec decision 4 describes.

- [ ] **Step 1: Failing integration tests.**
  - `test_new_file_creates_document_and_version_1`.
  - `test_same_hash_is_duplicate_even_with_other_filename`.
  - `test_new_hash_same_filename_is_next_version`.
  - `test_failed_hash_can_be_uploaded_again`.
  - `test_concurrent_identical_uploads_create_one_version`: `asyncio.gather` of two `register_upload` calls → exactly one `duplicate is False`.
  - `test_claim_is_fifo_and_skips_locked`: two concurrent `claim_next` calls → two different versions.
  - `test_claim_returns_none_when_empty`.
  - `test_complete_cuts_over`: v1 `superseded`, v2 `indexed` with counts, durations and `finished_at`.
  - `test_fail_sets_reason`; `test_requeue_processing_counts`.
  - `test_delete_busy_raises`; `test_delete_returns_queued_ids_and_cascades`; `test_delete_missing_raises`.
  - `test_get_document_lists_versions_newest_first`.
- [ ] **Step 2:** `uv run pytest -m integration tests/api/persistence/test_documents_integration.py -v` → FAIL.
- [ ] **Step 3:** Implement the schemas and the repository: SQLAlchemy 2.1 core/ORM statements over `AsyncEngine`, one transaction per method.
- [ ] **Step 4:** run again → PASS. `make imports` → PASS.

---

### Task 5: Pipeline and failure reasons

**Files:**
- Create: `src/doctrace/api/ingestion/pipeline.py`, `src/doctrace/api/ingestion/failures.py`
- Test: `tests/api/ingestion/test_pipeline.py`, `tests/api/ingestion/test_failures.py`, `tests/api/ingestion/test_pipeline_models.py` (`@pytest.mark.models` + `integration`)

**Interfaces:**
- Consumes: `ParsingStage`, `NormalizationStage`, `ChunkingStage`, `IndexingStage` and their inputs; `IngestionJob`, `IngestionOutcome` (Task 4); `open_ollama_embedder` (Task 2).
- Produces:
  - `class IngestionStages` (frozen dataclass): `parse: Callable[[ParseInput], ParsedDocument]`, `normalize: Callable[[ParsedDocument], NormalizedDocument]`, `chunk: Callable[[ChunkInput], ChunkedDocument]`, `index: Callable[[IndexInput], IndexResult]`.
  - `build_stages(settings: ApiSettings, vector_index: VectorIndex, embedder: DenseEmbedder, tracer: Tracer) -> IngestionStages`.
  - `class IngestionPipeline`: `__init__(self, build: Callable[[], IngestionStages])` builds lazily on the first `run`, once; `run(self, job: IngestionJob, pdf: bytes) -> IngestionOutcome` (sync). `parse`, `normalize` and `chunk` are timed in the pipeline; `embed` and `upsert` come from `IndexResult`.
  - `failure_reason(error: BaseException, trace_id: str) -> str` (verbatim texts in Global Constraints; `ServiceUnavailableError` is wrapped by the worker after its retries, so here it maps like any `DocumentProcessingError`).

- [ ] **Step 1: Failing tests** (fake stages returning `document_builder` objects):
  - `test_run_returns_counts_and_all_five_durations`.
  - `test_stages_built_once_across_runs`.
  - `test_index_gets_previous_version_id_from_job`.
  - `test_stage_error_propagates`.
  - `test_failure_reason_texts` (parametrized over the four reasons).
  - Models test `test_pipeline_runs_text_pdf_end_to_end`: real Docling and tokenizer, `FakeEmbedder`, `FakeVectorIndex`, `tests/engine/fixtures/text.pdf` → `page_count == 3`, `chunk_count > 0`.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** `uv run pytest tests/api/ingestion -v` and `uv run pytest -m models tests/api/ingestion -v` → PASS.

---

### Task 6: IngestionWorker

**Files:**
- Create: `src/doctrace/api/ingestion/worker.py`
- Test: `tests/api/ingestion/test_worker.py` (fakes: an in-memory repository, a scripted pipeline, `FakeVectorIndex`, a `tmp_path` `UploadStore`, a recording `sleep`)

**Interfaces:**
- Consumes: the repository methods from Task 4 (the worker defines a `Protocol` `IngestionQueue` with exactly the ones it calls); `IngestionPipeline.run`; `UploadStore.path_for/remove/remove_partials`; `VectorIndex.delete_version/delete_versions_except`; `QdrantVectorIndex.ensure_collection` (passed as a callable `ensure_collection: Callable[[], None]`).
- Produces:
  - `class IngestionWorker`: `__init__(self, queue, pipeline, uploads, vector_index, ensure_collection, tracer, sleep=asyncio.sleep)`.
  - `async run(self) -> None`: recovery, then the loop; never returns until cancelled.
  - `wake(self) -> None`.
  - `RETRY_DELAYS_SECONDS`, `MAX_LOOP_BACKOFF_SECONDS = 60`.
  - The pipeline and the Qdrant calls run in a private `ThreadPoolExecutor(max_workers=1)`, shut down with `wait=False, cancel_futures=True` when `run` is cancelled.

- [ ] **Step 1: Failing tests.**
  - `test_startup_recovery_requeues_and_sweeps_before_claiming`: order is `requeue_processing` → `remove_partials` → `ensure_collection` → `delete_versions_except(indexed ids)` → first claim.
  - `test_sweep_skipped_when_qdrant_down`: `ensure_collection` raises `ServiceUnavailableError` → logged, the loop still claims, and `ensure_collection` is called again (successfully) before the first pipeline run; once it succeeds, it isn't called again.
  - `test_success_cuts_over_then_deletes_previous_then_removes_file`: in that order; `record_deleted_chunks` gets the returned count.
  - `test_delete_previous_failure_keeps_indexed`.
  - `test_processing_error_fails_with_reason_and_cleans_up`: `NoTextLayerError` → `fail(..., "no text layer (scanned PDFs are not supported)")`, `delete_version(this)`, file removed.
  - `test_missing_file_fails_with_upload_file_missing`.
  - `test_outage_retried_then_succeeds`: the pipeline raises `ServiceUnavailableError` twice → sleeps `[5, 30]`, then `complete`.
  - `test_outage_exhausted_fails`: four raises → sleeps `[5, 30, 120]`, reason `service unavailable: <msg> (retried 3 times)`.
  - `test_cutover_error_requeues_and_loop_continues`: `complete` raises once → `requeue(version)`, loop backoff sleep `1`, the next iteration completes it.
  - `test_previous_version_is_read_at_claim_time`: v2 and v3 queued; v3's job has `previous_version_id == v2`.
  - `test_wake_starts_waiting_worker`.
  - `test_unexpected_error_reason_has_trace_id`.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement; `ingestion.run` wraps each attempt's version, with child spans `ingestion.cutover` and `ingestion.delete_previous`; `ingestion.sweep` carries `doctrace.deleted_count`. **Step 4:** `uv run pytest tests/api/ingestion/test_worker.py -v` → PASS.

---

### Task 7: DocumentService, routes, app wiring, liveness

**Files:**
- Create: `src/doctrace/api/documents/__init__.py`, `src/doctrace/api/documents/service.py`, `src/doctrace/api/routes/documents.py`
- Modify: `src/doctrace/api/app.py`, `src/doctrace/api/routes/health.py`, `tests/api/test_health.py`
- Test: `tests/api/test_documents_routes.py`, `tests/api/documents/test_service.py`

**Interfaces:**
- Produces:
  - `class DocumentService`: `__init__(self, repository, uploads: UploadStore, vector_index: VectorIndex, wake_worker: Callable[[], None])`.
    - `async upload(self, file: UploadFile) -> UploadResponse`: receive → `uuid7()` → promote → register; remove the promoted file on duplicate or error; wake on new.
    - `async list(self) -> list[DocumentView]`; `async get(self, document_id: UUID) -> DocumentDetail | None`.
    - `async delete(self, document_id: UUID) -> None`: the repository delete, then `delete_document` in a thread (an error is logged, not raised), then remove the files of the queued versions.
  - `get_document_service(request: Request) -> DocumentService` (FastAPI dependency reading `app.state.document_service`).
  - `create_app(settings=None, tracer_provider=None, readiness_checks=None, run_ingestion: bool = True)`. When true, the lifespan opens `open_qdrant_index` and `open_ollama_embedder`, builds the repository, `UploadStore`, `IngestionPipeline(lambda: build_stages(...))`, the worker and the service, and starts `worker.run()` as a task, cancelled on exit. It installs `BodyLimitMiddleware("/documents", max_upload_bytes + MULTIPART_OVERHEAD_BYTES)`.
  - `GET /health/live`: `503` with `{"status": "unavailable"}` when `app.state.ingestion_task` exists and is done; `LivenessResponse.status: Literal["ok", "unavailable"]`.

- [ ] **Step 1: Failing tests** (routes on a bare `FastAPI()` with the router and a dependency-overridden fake service):
  - `test_upload_new_is_202_with_location`.
  - `test_upload_duplicate_is_200`.
  - `test_upload_rejections_map_to_status` (parametrized: `NotAPdfError` → 415, `UploadTooLargeError` → 413, `InvalidUploadError` → 422).
  - `test_get_missing_is_404`; `test_delete_busy_is_409`; `test_delete_is_204`; `test_list_returns_documents`.
  - Service: `test_duplicate_removes_promoted_file`; `test_register_error_removes_promoted_file`; `test_new_upload_wakes_worker`; `test_delete_tolerates_qdrant_failure`.
  - Health: existing tests pass with `run_ingestion=False`; `test_live_is_503_when_worker_task_done`.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** `make test` → PASS; `make imports` → PASS.

---

### Task 8: End to end, docs

**Files:**
- Create: `tests/api/test_documents_integration.py` (`@pytest.mark.integration`; `TestClient(create_app(ApiSettings()))` against `make up` services, upload dir in `tmp_path`, polling `GET /documents/{id}` until terminal with a 120 s timeout)
- Modify: `docs/STACK.md`, `docs/DESIGN.md`

- [ ] **Step 1: Tests.**
  - `test_upload_indexes_text_pdf`: `indexed`, `page_count == 3`, all five durations present.
  - `test_reupload_same_file_is_duplicate`.
  - `test_changed_file_same_name_supersedes_and_reuses`: v2 = `text.pdf` bytes + `b"\n% v2\n"` → v1 `superseded`, `chunks_embedded == 0 < chunk_count`, `chunks_deleted == v1 chunk_count`.
  - `test_scanned_pdf_fails_with_message`: `scanned.pdf`.
  - `test_delete_removes_rows_and_points`.
- [ ] **Step 2:** `make test-integration` → PASS.
- [ ] **Step 3: Live check.** `make up`; `curl -F 'file=@tests/engine/fixtures/text.pdf;type=application/pdf' http://127.0.0.1:8000/documents` → `202`; poll until `indexed`. Upload again, and run `docker --context default compose restart api` while it is `processing` → it ends `indexed` after the restart. `curl -X DELETE` → `204`. Spans visible in the console exporter.
- [ ] **Step 4: Docs.** STACK.md: a "Background processing" row (Postgres queue with `SKIP LOCKED`, an in-process single worker, and why not `BackgroundTasks`/Redis); `python-multipart` in the API row. DESIGN.md ingestion step 1: `GET /documents`, and `DELETE` returns `409` while processing.

---

### Task 9: Finish

- [ ] `/clean-code:review <changed files> --fix` until `approve`; `make check` passes; present for the author's review.

## After approval

Logical commits (e.g. `build: run the engine in the api image with a models-init step`, `feat(engine): service-unavailable errors and sweep delete`, `feat(api): upload store and body limit`, `feat(api): document repository`, `feat(api): ingestion pipeline and worker`, `feat(api): documents endpoints`, `docs: ingestion api spec, plan, stack and design`), push `task/06-ingestion-api`, open a ready PR, wait for it. After merge: switch to `main`, pull, delete the branch locally and remotely, tick task 6 in `docs/PROGRESS.md`, commit `docs: mark task 6 done`, push.
