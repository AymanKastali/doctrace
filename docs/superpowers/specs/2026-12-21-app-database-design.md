# Task 3 — App database: design

Date: 2026-12-21 · Parent design: [`docs/DESIGN.md`](../../DESIGN.md) · Stack: [`docs/STACK.md`](../../STACK.md)
· Previous task: [compose stack](2026-12-21-compose-stack-design.md)

## Intent

Give the app its relational schema in the `app` Postgres database: documents and
their versions (with ingestion status, counts and timings), conversations, turns
and citation snapshots. The schema is created and evolved only by versioned
migrations, applied by a one-shot step before the API starts. After this task,
task 6 (ingestion API) and task 13 (chat API) only add the queries they need;
they never have to design tables or wire a database connection.

## Goals

1. SQLAlchemy 2.x ORM models (typed `Mapped[...]` declarative style) for
   `documents`, `document_versions`, `conversations`, `turns` and `citations`,
   in one persistence module of `doctrace_api`.
2. Alembic migrations, async (psycopg 3), with one reviewed initial revision
   that creates the whole schema and drops it on downgrade.
3. Integrity enforced by the database, not only by the app: primary and foreign
   keys, `ON DELETE` rules, unique constraints, `CHECK` constraints for status
   values and value ranges, deterministic constraint names.
4. A one-shot `migrate` compose service that upgrades to `head` before the API
   starts; the same command runs on the host via `make migrate`.
5. One async engine per API process, created in the lifespan and disposed on
   shutdown; the Postgres readiness check runs through it, and every SQL
   statement appears as a child span (OpenTelemetry SQLAlchemy instrumentation).
6. Integration tests prove the migrations round-trip, match the models, and that
   every constraint rejects what it should.

## Non-goals (this task)

- Repositories / queries and the routes that use them: task 6 (documents) and
  task 13 (conversations, turns, citations) add exactly what they need.
- Columns no design section asks for yet: the grounding verdict and the
  inspector payload of a turn are added by tasks 12/13 in their own migrations.
- Langfuse's `langfuse` database (task 16).
- Readiness failing when the schema is behind `head`: the `migrate` service
  gates the API in compose; on the host `make migrate` is a documented step.
- Data retention, backups, conversation deletion (no API for it in the design).

## Anti-goals

- Schema created by `metadata.create_all()` or by the API at startup: the
  migrations are the only source of DDL.
- Models and migrations that disagree (`alembic check` must report no drift).
- Migrations racing each other because every API replica runs them on start.
- A password in a log line, a span, `repr()` of a URL, or an image layer.
- Integration tests that touch the real `app` database's data.
- Postgres native `ENUM` types (painful to alter); status values are `text` +
  `CHECK`.

## Design

### Libraries (pinned exactly, added with `uv add`)

- `sqlalchemy[asyncio]` 2.1.x — ORM and async engine; driver `postgresql+psycopg`
  reuses `psycopg[binary]` already in the API.
- `alembic` 1.20.x — migrations.
- `opentelemetry-instrumentation-sqlalchemy` 0.67b2 — matches the FastAPI
  instrumentation already pinned.

All three go into `packages/api` (persistence is the API's job per the target
architecture). Library APIs are looked up with context7 during planning.

### Module layout

```
packages/api/src/doctrace_api/persistence/
  models.py        declarative Base (with naming convention) + the five tables
  database.py      database URL from ApiSettings; async engine factory
  migrate.py       `python -m doctrace_api.persistence.migrate`: upgrade to head
  migrations/      Alembic environment: env.py, script.py.mako, versions/
```

Alembic's `script_location` uses the package form
(`doctrace_api.persistence:migrations`), so migrations ship inside the wheel and
work from the non-editable install in the image. Dev config for the Alembic CLI
lives in the root `pyproject.toml` (`[tool.alembic]`), not a separate
`alembic.ini`. `env.py` takes its URL from `ApiSettings` (never from a config
file), runs async with `run_sync`, and doesn't call `logging.fileConfig` (structlog
owns logging).

### Schema

Every table: `id uuid` primary key with server default `uuidv7()` (native in
Postgres 18: time-ordered, index-friendly), timestamps `timestamptz` with server
default `now()`. Defaults live in the database so any writer gets them.
`MetaData(naming_convention=...)` gives every index and constraint a
deterministic name (`pk_`, `fk_`, `uq_`, `ck_`, `ix_`), so later migrations can
drop or alter them by name.

**`documents`** — a logical document, identified by its filename.

| Column | Type | Rules |
|---|---|---|
| `id` | uuid | PK |
| `filename` | text | not null, unique (a re-upload with the same name is a new version) |
| `created_at` | timestamptz | not null |

**`document_versions`** — one uploaded file and its ingestion run.

| Column | Type | Rules |
|---|---|---|
| `id` | uuid | PK |
| `document_id` | uuid | FK → `documents`, `ON DELETE CASCADE`, indexed |
| `version_number` | integer | not null, ≥ 1, unique per `document_id` |
| `sha256` | text | not null, `CHECK` 64 lowercase hex chars |
| `size_bytes` | bigint | not null, > 0 |
| `status` | text | not null, default `queued`, `CHECK IN (queued, processing, indexed, superseded, failed)` |
| `failure_reason` | text | `CHECK`: not null exactly when `status = failed` |
| `page_count`, `chunk_count`, `chunks_embedded`, `chunks_deleted` | integer | nullable (known once processed), each ≥ 0 |
| `stage_durations_ms` | jsonb | not null, default `{}` (stage name → ms; stages evolve, so no column per stage) |
| `created_at` | timestamptz | not null (= queued at) |
| `started_at`, `finished_at` | timestamptz | nullable |

Lifecycle: `queued → processing → indexed | failed`. When a newer version of
the same document reaches `indexed`, the previous `indexed` one becomes
`superseded` in the same transaction (task 6): its stale chunks are gone from
Qdrant, so it must no longer count as live.

- Partial unique index on `document_id WHERE status = 'indexed'`: a document
  has at most one current version, so "the current version" is a single row
  found by status, never a guess among several.
- Partial unique index on `sha256 WHERE status IN ('queued', 'processing',
  'indexed')`: two concurrent uploads of the same file can't both create a live
  version (document-level dedup is race-safe). A failed or superseded file can
  be uploaded again, so reverting a document to an earlier file (X → Y → X)
  creates version 3 instead of being rejected.

The current version is derived from status, not stored as a pointer, so there's
no circular foreign key to keep consistent.

**`conversations`**

| Column | Type | Rules |
|---|---|---|
| `id` | uuid | PK |
| `created_at` | timestamptz | not null |

**`turns`** — one question and its answer.

| Column | Type | Rules |
|---|---|---|
| `id` | uuid | PK |
| `conversation_id` | uuid | FK → `conversations`, `ON DELETE CASCADE` |
| `position` | integer | not null, ≥ 1, unique per `conversation_id` (orders the history) |
| `question` | text | not null |
| `answer` | text | not null |
| `document_ids` | uuid[] | not null, `CHECK cardinality ≥ 1`: the explicit selection the question was searched against (a snapshot, so no FK); "all documents" is expanded to ids by task 13 so the record says what was actually searched |
| `trace_id` | text | not null, `CHECK` 32 lowercase hex chars (links to the trace) |
| `created_at` | timestamptz | not null |

**`citations`** — the snapshot that keeps old answers resolvable after a
document is re-indexed or deleted (DESIGN: "Citations survive re-indexing").

| Column | Type | Rules |
|---|---|---|
| `turn_id` | uuid | FK → `turns`, `ON DELETE CASCADE` |
| `number` | integer | ≥ 1; PK is (`turn_id`, `number`): the `[n]` in the answer |
| `document_id` | uuid | nullable FK → `documents`, `ON DELETE SET NULL` (null = source deleted) |
| `chunk_id` | uuid | not null: the Qdrant point id at answer time (no FK, Qdrant isn't relational) |
| `filename` | text | not null |
| `page_start`, `page_end` | integer | not null, `1 ≤ page_start ≤ page_end` |
| `chunk_text` | text | not null |

### Running migrations

- **Compose:** a `migrate` service built from the API image
  (`command: python -m doctrace_api.persistence.migrate`), `restart: "no"`, same
  hardening, non-root user and Postgres secret as `api`, `depends_on` Postgres
  healthy. `api` gains `depends_on: migrate: service_completed_successfully`.
  Re-running is a no-op at `head`. Only one process ever migrates.
- **Host:** `make migrate` (upgrade to head) and `make migration
  message="..."` (autogenerate a new revision for review, then format it with
  ruff). Autogenerated revisions are always read and edited before they land.
- Each migration runs in one transaction (Postgres has transactional DDL).
- `migrate` logs through structlog (start, from-revision, to-revision, done).

### Engine in the API

- `database.py` builds the URL with `sqlalchemy.URL.create(...)` from
  `ApiSettings` (password from `SecretStr`; the URL masks it when rendered) and
  creates the engine with `pool_pre_ping=True` and a connect timeout.
- The lifespan creates the engine, instruments it for OpenTelemetry with the
  app's tracer provider, hands it to the readiness check, and on shutdown
  removes the instrumentation and disposes it. Storing it on `app.state` and a
  session factory arrive with the first repository (task 6).
- `PostgresCheck` runs `SELECT 1` through the engine instead of opening its own
  psycopg connection. Failure reasons still name only the exception type.
- No new variables: the five existing `DOCTRACE_POSTGRES_*` variables suffice.
  They move into their own `PostgresSettings(CoreSettings)` class (same
  `secrets_dir` rule), which `ApiSettings` extends. `migrate` and `env.py` load
  only `PostgresSettings`, so the migration job needs only the Postgres secret,
  not the Qdrant key (least privilege).

### Architecture contracts

An import-linter contract keeps `sqlalchemy` and `alembic` inside
`doctrace_api.persistence` (plus the readiness check that uses the engine), in
the spirit of contract 6 of the foundation design; routes will reach the
database only through persistence code.

## Tests

- **Unit** (no services): URL built from settings carries host, port, db and
  user and never renders the password; the engine factory applies the pool
  settings; `PostgresCheck` maps a SQLAlchemy connection error to
  `DependencyUnavailableError` with only the exception type; the API lifespan
  disposes the engine on shutdown. Model metadata sanity: every constraint and
  index has a convention name.
- **Integration** (`@pytest.mark.integration`, needs `make up`). A session
  fixture creates a throwaway database (`doctrace_test_<random>`) on the compose
  Postgres and drops it afterwards; the `app` database is never touched.
  - `upgrade head` → `downgrade base` → `upgrade head` succeeds, and `base`
    leaves no tables or types behind.
  - `alembic check` reports no drift between the models and `head`.
  - Constraints: duplicate filename rejected; duplicate version number per
    document rejected; a second live version with the same `sha256` rejected,
    allowed when the first one is `failed` or `superseded`; a second
    `indexed` version of one document rejected; unknown status rejected; `failed`
    without a reason (and a reason without `failed`) rejected; malformed
    `sha256` / `trace_id` rejected; empty `document_ids` rejected; duplicate turn position rejected; invalid
    page range rejected.
  - Deletes: a document deletes its versions; its citations keep their snapshot
    with `document_id` set to null; a conversation deletes its turns and their
    citations.
  - Server defaults: ids are UUIDv7, timestamps filled, `status` = `queued`,
    `stage_durations_ms` = `{}`.
- Migration and Alembic environment code is exercised by the integration tests;
  if it can't count toward the unit-test coverage floor, it's excluded from
  coverage with a comment saying why. The 90 % floor stays.

## Acceptance

1. `make check` passes (including the new import-linter contract).
2. `make up` on a fresh volume: `migrate` exits 0 after creating the schema,
   then `api` becomes healthy. A second `make up`: `migrate` logs it's already
   at `head` and exits 0.
3. `docker compose exec postgres psql -U app -d app -c '\dt'` lists the five
   tables and `alembic_version`.
4. `make migrate` on the host against the compose Postgres is a no-op at `head`.
5. `make test-integration` passes; afterwards no `doctrace_test_*` database
   remains.
6. A `/health/ready` request's trace shows the `SELECT 1` as a child span; no
   span or log line contains the Postgres password.
7. `.env.example`, `CLAUDE.md` commands, `STACK.md` (SQLAlchemy + Alembic) and
   `make help` document the new pieces.

## Calls made by Claude

- **SQLAlchemy 2.1 ORM + Alembic** for the "migrations tool" DESIGN leaves to
  the builder: the Python standard pairing, typed models, autogenerate plus
  `alembic check` to catch drift. Alternatives (raw SQL migrations, SQLModel)
  give less drift protection or add a layer.
- **Async engine on psycopg 3**: FastAPI is async and psycopg is already a
  dependency.
- **Migrations run as a one-shot compose service**, not on API startup: one
  migrator, no races, and a failed migration stops the API from starting.
- **Persistence lives in `doctrace_api`**, as the foundation's target
  architecture says.
- **UUIDv7 primary keys generated by Postgres 18** (`uuidv7()`).
- **Status as `text` + `CHECK`**, not a native enum.
- **Versions keyed by filename**: same name = new version (DESIGN, ingestion
  step 6); same hash = dedup via the partial unique index.
- **`superseded` status** for versions replaced by a newer indexed one, with
  at most one `indexed` version per document; dedup counts only live versions,
  so reverting to an earlier file works.
- **`PostgresSettings` split out of `ApiSettings`**, so `migrate` runs with the
  Postgres secret only.
- **`turns.document_ids` must be non-empty**: "all documents" is stored as the
  explicit ids searched.
- **Per-stage timings as `jsonb`**, counts as columns.
- **Turns store the selected `document_ids` as a `uuid[]` snapshot**, since the
  selector can change between turns of one conversation.
- **Citations snapshot filename, pages and chunk text**, with a nullable
  `document_id` (`SET NULL`) to tell whether the source still exists.
- **Verdict and inspector payload columns deferred** to the tasks that produce
  them; **repositories deferred** to tasks 6 and 13 (no unused code now).
- **Engine introduced now**, used by the readiness check, so it isn't
  speculative; the session factory waits for its first user.
- **Downgrades are written and tested** (round-trip), even though production
  rolls forward.
- **Throwaway test database per integration session**, created with the `app`
  role (the official image makes it a superuser).

## Left to the builder

Exact patch versions, the revision file naming template, pool sizes and the
connect timeout value, fixture structure, the exact import-linter contract
form, and Makefile recipe details.
