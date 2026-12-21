# Task 6 — Ingestion API: design

Date: 2026-12-21 · Parent design: [`docs/DESIGN.md`](../../DESIGN.md) · Stack: [`docs/STACK.md`](../../STACK.md)
· Previous task: [indexing](2026-12-21-indexing-design.md)

## Intent

Turn the engine's stages (parse → normalize → chunk → index) into a working ingestion
service: a user uploads a PDF, gets an id back at once, and watches its status move
from `queued` to `indexed` (or `failed` with a clear reason). It also covers the
document list, the detail view and delete. This is DESIGN "Ingestion", steps 1–2,
plus the wiring around steps 3–7, which tasks 4 and 5 built.

Pipeline visibility is the top priority, so every version records its counts and
per-stage timings in Postgres, every run is one trace, and the API returns all of it.

The author asked for every call in this task to follow best practice without a round
of questions. Every decision below is therefore **my call** unless DESIGN.md or an
earlier spec already made it.

## Goals

1. `POST /documents`, `GET /documents`, `GET /documents/{id}`, `DELETE /documents/{id}`
   with Pydantic request and response models and the status codes below.
2. **Safe uploads:** stream to disk with a byte cap that holds even when
   `Content-Length` is wrong or missing; check the content type and the `%PDF-` magic
   bytes; sanitize the filename. The request never holds the whole file in memory.
3. **Dedup at document level** by SHA-256 (DESIGN step 2), safe under concurrent
   uploads of the same file.
4. **Durable background processing:** a queued upload survives an API restart, and a
   version is never left in `processing` after one.
5. **Cutover as the indexing spec defines it:** one Postgres transaction flips N → `superseded`
   and N+1 → `indexed`, then N's points are deleted and counted.
6. **No orphaned points:** Qdrant points of failed, superseded or deleted versions are
   removed right away, and a startup sweep removes any that a crash left behind.
7. The API container can run the pipeline **offline**: the engine's libraries are in
   the image, and an init step downloads the Docling models and tokenizer into a volume
   once.

## Non-goals (this task)

- A separate worker service, Redis, or a task-queue library (see decision 1).
- Retry or cancel endpoints, progress percentages, pagination, downloading the
  original file, virus scanning, rate limiting. Re-uploading a failed file is the retry.
- UI (task 14), chat, retrieval (task 9 reads the indexed version ids this task maintains).
- New columns: the task 3 schema already holds every count and timing this task records.

## Anti-goals

- Blocking the event loop with parsing or embedding: health checks and other requests
  must keep answering while a 200-page PDF is processed.
- A version stuck in `processing` forever after a crash or `make down`.
- Reading an unbounded request body into memory or onto disk.
- Accepting a file that isn't a PDF because its name or content type says so.
- Chat seeing points of a deleted document, or of two versions of one document.
- Any network call at runtime except to the compose services.

## Decisions

**1. Postgres is the job queue; the worker runs inside the API process.**
`document_versions` already holds a status per version, so a `queued` row *is* the
job: no second source of truth, no new service. One worker coroutine, started and
stopped by the API's lifespan, claims the oldest queued version with
`UPDATE … WHERE id = (SELECT … WHERE status = 'queued' ORDER BY created_at LIMIT 1
FOR UPDATE SKIP LOCKED) RETURNING …`, setting `processing` and `started_at` in the same
statement. It runs the synchronous pipeline in a dedicated single-thread executor
(`run_in_executor`), so the event loop stays free and one PDF is processed at a time
(Docling's memory use makes parallel runs a bad trade on the author's laptop).
FastAPI's `BackgroundTasks` was rejected because it isn't durable: a restart loses the job.
A separate worker container, Redis or arq were rejected as scaling infrastructure, a
non-goal for a single-user app. Because the queue lives in Postgres, moving the worker
into its own service later would change only the composition root.

Wake-up: the upload route sets an in-process `asyncio.Event` after its commit, and the
worker drains the queue until it's empty, then waits on the event. No polling interval
is needed, because only this process creates queued rows.

**2. Startup recovery, in this order, before the worker claims anything.** Every step
below is safe only because there is exactly one worker; the compose file runs one API replica.
1. Versions in `processing` go back to `queued`, because their run died with the
   previous process. Re-running a version is idempotent (indexing spec: same point ids).
2. Leftover `*.part` files in the upload directory are removed.
3. **Sweep:** delete every Qdrant point whose `version_id` is not an `indexed` version
   in Postgres. This covers crashes between cutover and delete, failed runs, and
   deletes whose Qdrant call failed. Re-queued versions lose their partial points and
   rewrite them. It needs one new `VectorIndex` port method,
   `delete_versions_except(kept_version_ids) -> int`: one Qdrant delete-by-filter
   (`must_not` + `MatchAny` on `version_id`; an empty filter when nothing is kept),
   counted first like the other deletes. That is simpler than listing version ids
   through facets, which are approximate and paginated. The sweep is one span
   (`ingestion.sweep`) and logs the count.
   If Qdrant is down, the sweep is logged and skipped, never fatal; the next start retries.

**3. Uploaded files live on a volume until their version finishes.** Files go to
`DOCTRACE_UPLOAD_DIR` (a named volume `uploads` in compose; `data/uploads` locally,
git-ignored). The request streams the file to `<uuid4>.part`, hashing and counting as it
goes. It then generates the version id in Python (`uuid.uuid7()`, the same order as
the database's `uuidv7()` default), renames the file to `<version_id>.pdf`, and inserts
the row with that id. If the insert fails or turns out to be a duplicate, it removes
that file. Each upload's file name is its own new id, so a concurrent duplicate can
never delete the winner's file, and the worker never sees a row before its file exists. The worker deletes the stored file once its version reaches
`indexed` or `failed`. A queued version whose file is missing fails with
`upload file missing`.

**4. Delete refuses while a version is processing.** `DELETE` locks the document's
version rows (`FOR UPDATE`). If one is `processing`, it returns `409 Conflict` and the
UI asks the user to wait. Otherwise it deletes the document (versions cascade; citations
keep their snapshots through `SET NULL`, as task 3 designed), commits, then calls
`delete_document` on Qdrant and removes stored files of queued versions. Postgres goes
first because a document without points is broken, while points without a document are
invisible to chat (retrieval filters on indexed version ids) and are removed by the sweep.
If the Qdrant call fails after the commit, the API logs it and still returns `204`.
The worker's `SKIP LOCKED` claim and this lock can't both win, so a queued version
can't start processing while its document is being deleted.

**5. Validation rules.**

| Check | Rejection |
|---|---|
| Multipart field `file` present, filename non-empty after sanitizing | `422` |
| Part content type is `application/pdf` | `415` |
| `Content-Length` header (when present) above cap + multipart overhead | `413`, before reading the body |
| Bytes read exceed `DOCTRACE_MAX_UPLOAD_BYTES` (default 50 MiB) | `413`, temp file removed |
| Empty file | `422` |
| File doesn't start with `%PDF-` | `415` |

Filename sanitizing: take the last path segment (both `/` and `\`), NFC-normalize,
drop control characters, trim whitespace, and require at most 255 UTF-8 bytes (`422`
otherwise). The filename stays as the user sent it otherwise, because it is the
document's identity (task 3: a re-upload with the same filename becomes a new version)
and the citation label. Encrypted or corrupt PDFs pass upload and fail in parsing with
Docling's reason. Planning checks with context7 how the pinned Starlette spools
multipart files and which limits it exposes. If it buffers the whole part before the
handler runs, the size cap moves into a streaming parser or a request-size guard, so
the cap holds before buffering.

**6. Dedup and versioning rules** (DESIGN step 2 and task 3's constraints):
- Same SHA-256 as a live version (`queued`, `processing`, `indexed`) → `200` with that
  existing document and version, `duplicate: true`, no work. This is document-level
  dedup, so it holds even when the new upload has a different filename.
- New hash, known filename → a new version of that document (`version_number = max + 1`).
- New hash, new filename → a new document, version 1.
- A hash whose only versions are `failed` or `superseded` counts as new, so re-uploading
  a failed file retries it.
- Races are settled by the database: `ON CONFLICT` on `documents.filename`, and the
  `uq_document_versions_live_sha256` partial index for concurrent identical uploads.
  The loser re-reads and answers as a duplicate.

Versions are processed in upload order. The previous version passed to indexing is the
document's `indexed` version at **claim** time, so v2 and v3 queued back to back index
v2 against v1, then v3 against v2.

**7. Failure reasons are user-facing text** (after call A's retries for outages). `NoTextLayerError` →
`no text layer (scanned PDFs are not supported)` (DESIGN wording). Any other
`DocumentProcessingError` → its message. Anything else → `unexpected error (trace <trace_id>)`,
with the traceback logged and recorded on the span. Then: status `failed`,
`finished_at`, a best-effort `delete_version` of the failed version's points, and
removal of its stored file.

## The run of one version

One root span `ingestion.run` (attributes `document_id`, `version_id`, `version_number`,
`filename`). The stages' existing spans (`ingestion.parse`, …, `ingestion.index`) are its
children, plus `ingestion.cutover` and `ingestion.delete_previous`.

1. Read the stored file; parse; normalize; chunk; index (the collection exists
   already; see call C) with
   `previous_version_id = indexed version at claim time`.
2. Cutover transaction: previous `indexed` → `superseded`; this version → `indexed` with
   `page_count`, `chunk_count`, `chunks_embedded` (the stage's `embedded_count`),
   `stage_durations_ms` (`parse`, `normalize`, `chunk`, `embed`, `upsert`), `finished_at`.
3. `delete_version(previous)` → `chunks_deleted` on the **new** version (the number of
   points this run removed). If it fails, log it; the sweep removes them later.
4. Remove the stored file.

The engine (Docling converter with its loaded models, tokenizer, Ollama and Qdrant
clients) is built once, on the first run, so API startup and the unit tests stay fast
and readiness doesn't wait on model loading.

## API

| Endpoint | Success | Errors |
|---|---|---|
| `POST /documents` (multipart `file`) | `202` + `Location: /documents/{id}` for new work; `200` for a duplicate | `413`, `415`, `422` |
| `GET /documents` | `200`, list newest first | |
| `GET /documents/{id}` | `200` | `404` |
| `DELETE /documents/{id}` | `204` | `404`, `409` |

Response models (Pydantic, in `doctrace.api`):
- `VersionView`: `id`, `version_number`, `status`, `failure_reason`, `sha256`, `size_bytes`,
  `page_count`, `chunk_count`, `chunks_embedded`, `chunks_deleted`, `stage_durations_ms`,
  `created_at`, `started_at`, `finished_at`.
- `DocumentView`: `id`, `filename`, `created_at`, `latest_version: VersionView`,
  `indexed_version_id: UUID | None`.
- `DocumentDetail`: `DocumentView` plus `versions: list[VersionView]`, newest first.
- `UploadResponse`: `document: DocumentView`, `version: VersionView`, `duplicate: bool`.

Errors use FastAPI's standard `{"detail": …}` body.

## Module layout

```
src/doctrace/api/
  schemas/documents.py          response models above (a leaf module: persistence and routes share it)
  ingestion/jobs.py             NewVersion, IngestionJob, IngestionOutcome (persistence and the worker share them)
  routes/documents.py           HTTP only: parse request, call the service, map errors → status codes
  documents/service.py          DocumentService: upload, list, get, delete
  ingestion/body_limit.py       ASGI middleware: caps the upload request body
  ingestion/uploads.py          UploadStore: stream to disk with cap, hash, magic bytes, filename
  ingestion/pipeline.py         sync composition root: builds the engine lazily, runs one version
  ingestion/failures.py         error → user-facing failure reason
  ingestion/worker.py           async loop: startup recovery, claim, run in executor, cutover, failure
  persistence/documents.py      DocumentRepository: dedup insert, claim, cutover, fail, list, get, delete, requeue
src/doctrace/engine/ports/vector_index.py    + delete_versions_except()
src/doctrace/engine/adapters/qdrant/index.py + delete_versions_except(), open_qdrant_index()
src/doctrace/engine/adapters/ollama/embedder.py + open_ollama_embedder()
src/doctrace/engine/documents.py             + ServiceUnavailableError
```

The SQLAlchemy contract stays intact: only `persistence` touches the database, and it
returns plain models. The routes depend on the repository and worker through FastAPI
dependencies, so tests can swap in fakes.

## Container and dependencies

- `pyproject.toml`: the `api` extra gains `doctrace[engine]` (the API now runs the
  pipeline) and `python-multipart` (FastAPI's form parser), both at exact pins.
- `Dockerfile`: create `/var/lib/doctrace/uploads` and `/var/lib/doctrace/models` owned
  by uid 10001, so named volumes mounted there inherit the owner.
- `compose.yaml`:
  - A new one-shot `models-init` service on the API image runs
    `python -m doctrace.engine.adapters.docling.download` into the `doctrace_models`
    volume. It is the only container that downloads, and it must be idempotent (skip
    what's already there).
  - `api` depends on it (`service_completed_successfully`), mounts the models volume
    read-only, mounts `uploads` read-write, and sets `DOCTRACE_MODELS_DIR`,
    `DOCTRACE_UPLOAD_DIR`, `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
  - The single API replica is stated in a comment (decision 2 relies on it).
- The README update waits for task 20. `make up` must still bring everything up from
  scratch.

## Settings

New `ApiSettings` fields, added to `.env.example` and `.env`:

| Variable | Default | Meaning |
|---|---|---|
| `DOCTRACE_UPLOAD_DIR` | `data/uploads` | Where uploaded PDFs wait until their version finishes |
| `DOCTRACE_MAX_UPLOAD_BYTES` | `52428800` | Upload size cap (50 MiB, DESIGN) |

`data/` is added to `.gitignore`.

## Docs touched in this task

- STACK.md: one row for background processing (Postgres-backed queue, in-process worker,
  and why), and `python-multipart` added to the API row.
- DESIGN.md ingestion step 1: add `GET /documents` and `DELETE` semantics (`409` while
  processing) in a line.

## Testing

- **Unit (no services):** upload validation (each row of the table, filename sanitizing,
  cap exceeded mid-stream, temp file cleaned up); failure-reason mapping; worker logic on
  a fake repository and a fake pipeline (success: cutover, then previous points deleted,
  then file removed; failure: `failed` + reason + points deleted + file removed; delete of
  previous points fails → still `indexed`; an outage retried then recovered, and one
retried 3 times then `failed`; a cutover error re-queues the version and the loop keeps
running; readiness reports a dead worker); startup recovery order; routes through
  dependency overrides (status codes, `Location`, duplicate `200`, `409`, `404`).
- **Integration (`@pytest.mark.integration`, Postgres + Qdrant + Ollama + models):**
  - Upload a small PDF, wait until it's `indexed`, check counts and timings.
  - The same file again → `200 duplicate`, no new version.
  - A changed file with the same filename → v2 `indexed`, v1 `superseded`, v1's points
    gone, `chunks_embedded < chunk_count`.
  - A PDF with no text layer → `failed` with the DESIGN message.
  - Delete → rows and points gone; delete while processing → `409`.
  - Two concurrent identical uploads → one version.
  - `SKIP LOCKED` claim; recovery re-queues a `processing` version; the sweep removes
    planted orphan points.

## Calls made after the builder check (author: Claude)

**A. A brief outage retries; it doesn't fail the version.** "Ollama was restarting" must
not look like "your PDF is bad" and cost the user a re-upload. The Ollama and Qdrant
adapters raise a new `ServiceUnavailableError(IndexingError)` for connection errors and
timeouts, and keep plain `IndexingError` for everything else (a dimension mismatch, a
rejected input). On `ServiceUnavailableError` the worker re-runs the same version in
place, up to 3 attempts with exponential backoff (5 s, 30 s, 120 s), keeping its file
and its `processing` status. Re-runs are idempotent (same point ids). Only after the
last attempt does decision 7 apply, with the reason
`service unavailable: <step> (retried 3 times)`. No new column and no polling: the
retry lives inside the run. Attempts and backoff are constants, not settings.

**B. The worker loop never dies quietly.** Each iteration (claim, run, cutover, mark
failed) is wrapped. A Postgres or Qdrant error outside the stages is logged with the
version id, and the loop backs off (exponential, capped at 60 s) and continues. Before
it claims again, it puts the version it was holding, if any, back to `queued`, so a failed
cutover is retried, never left in `processing`. As a backstop, `GET /health/live`
answers `503` if the worker task has ended. A dead worker means the process itself is
broken, which is what liveness reports (readiness is about dependencies), and it's the
endpoint the container healthcheck hits, so `docker compose ps` shows the API as unhealthy.

**C. The Qdrant side is built at startup; only Docling and the tokenizer stay lazy.**
The lifespan builds the Qdrant adapter (no network call), and the startup sweep calls
`ensure_collection()` before `version_ids()`. A fresh stack therefore creates its
collection on first boot and sweeps an empty one without errors. If Qdrant is down at
startup, the sweep is skipped and logged as before, and `ensure_collection()` runs again
before the first version is processed. This matches the indexing spec, which said the
collection is created at API startup.

## Left to the builder

Exact pins, the executor's shutdown handling (the lifespan must not wait minutes for a
running parse; the recovery step covers an abandoned run), test PDFs (reuse task 4's
fixtures where possible), the repository's SQL shape and log wording.
