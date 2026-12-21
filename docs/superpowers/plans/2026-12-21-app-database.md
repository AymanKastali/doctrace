# App Database Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Project overrides (CLAUDE.md wins over the skills):** make **no commits** while developing. There are no per-task commit steps. Load the `clean-code` skill before writing production code (`src/`). No per-task review: when all tasks are done, run `/clean-code:review <changed files> --fix` until the verdict is `approve`, then `make check`, then present for the author's review. Commits, push and PR happen only after approval (see "After approval").

**Goal:** The `app` Postgres database gets its schema (documents, versions, conversations, turns, citations) from Alembic migrations applied by a one-shot `migrate` service, and the API holds one instrumented async engine that the readiness check uses.

**Architecture:** A new `doctrace_api.persistence` package holds the SQLAlchemy models, the engine factory, the Alembic environment with its revisions, and the `migrate` entry point. Postgres connection settings move into their own `PostgresSettings` class so the migration job carries only the Postgres secret. The API lifespan opens the engine (instrumented with OpenTelemetry), passes it to `PostgresCheck`, and disposes it on shutdown.

**Tech Stack (verified 2026-12-21, cp314):** `sqlalchemy[asyncio]==2.1.10` · `alembic==1.20.1` · `opentelemetry-instrumentation-sqlalchemy==0.67b2` (matches the FastAPI instrumentation) · existing `psycopg[binary]==3.3.10` as the driver (`postgresql+psycopg`) · Postgres 18.7 (`uuidv7()` built in). Context7 lookups done: Alembic async `env.py` + connection sharing via `config.attributes["connection"]`, `[tool.alembic]` in `pyproject.toml`, `URL.create`, `MetaData(naming_convention=...)`, `SQLAlchemyInstrumentor().instrument(engine=engine.sync_engine, tracer_provider=...)`, import-linter `protected` contract with `include_external_packages = true`.

**Spec:** [`docs/superpowers/specs/2026-12-21-app-database-design.md`](../specs/2026-12-21-app-database-design.md)

## Global Constraints

- Dependencies pinned exactly (`==`) with `uv add --package doctrace-api`; never hand-edit `uv.lock`.
- DDL only through Alembic revisions; `metadata.create_all()` appears nowhere, not even in tests.
- Status values exactly `queued`, `processing`, `indexed`, `superseded`, `failed` (`text` + `CHECK`, never a native enum).
- Primary keys `uuid` with server default `uuidv7()`; timestamps `timestamptz` with server default `now()`.
- Naming convention (exact): `"ix": "ix_%(table_name)s_%(column_0_N_name)s"`, `"uq": "uq_%(table_name)s_%(column_0_N_name)s"`, `"ck": "ck_%(table_name)s_%(constraint_name)s"`, `"fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s"`, `"pk": "pk_%(table_name)s"`.
- Error reasons, logs and spans name only exception types; the Postgres password never appears in any of them.
- No new environment variables. `.env` stays key-for-key with `.env.example`.
- Integration tests never write to the `app` database: they use a throwaway `doctrace_test_<hex>` database.
- Logging only through structlog; Alembic's own stdlib logs reach it through `configure_logging` (no `logging.fileConfig` in `env.py`).

## Review Focus

1. **Two app lifespans in one process** (the test suite, `uvicorn --reload`): `SQLAlchemyInstrumentor` is a singleton and skips `instrument()` when already active, so the second engine would silently emit no SQL spans. Shutdown must `uninstrument()`. Test in Task 4 (`test_sql_spans_in_two_consecutive_lifespans`).
2. **A password with URL-special characters** (`p@ss/w:rd%`): must reach Postgres unescaped and never render. Test in Task 1.
3. **`migrate` run twice / run while already at `head`:** must be a no-op that exits 0. Test in Task 3 (`test_upgrade_at_head_is_a_no_op`).
4. **`migrate` when Postgres is unreachable:** must exit non-zero (so compose keeps `api` from starting) with no password in the output. Test in Task 3 (`test_migrate_fails_without_database_and_hides_password`).
5. **Migration job without the Qdrant key** (least privilege): `PostgresSettings` must load with only the Postgres variables set. Test in Task 1.

---

### Task 1: Postgres settings and engine factory

**Files:**
- Modify: `packages/api/src/doctrace_api/settings.py`, `packages/api/pyproject.toml` + `uv.lock` (via `uv add --package doctrace-api "sqlalchemy[asyncio]==2.1.10" alembic==1.20.1 opentelemetry-instrumentation-sqlalchemy==0.67b2`)
- Create: `packages/api/src/doctrace_api/persistence/__init__.py`, `packages/api/src/doctrace_api/persistence/database.py`
- Test: `packages/api/tests/test_settings.py`, `packages/api/tests/persistence/test_database.py`

**Interfaces:**
- Produces:
  - `class PostgresSettings(CoreSettings)` in `settings.py`: the five `postgres_*` fields moved unchanged from `ApiSettings`, plus the `model_config` with the existing `secrets_dir` rule (moved here).
  - `class ApiSettings(PostgresSettings)`: `ollama_url`, `qdrant_url`, `qdrant_api_key`, `health_timeout_seconds` (unchanged values).
  - `database.py`: `CONNECT_TIMEOUT_SECONDS = 5`; `def database_url(settings: PostgresSettings) -> URL` (driver `postgresql+psycopg`, built with `URL.create`); `def create_database_engine(settings: PostgresSettings) -> AsyncEngine` (`pool_pre_ping=True`, `connect_args={"connect_timeout": CONNECT_TIMEOUT_SECONDS}`).

- [ ] **Step 1: Write the failing tests.**
  - `test_settings.py` (keep the existing four tests, they must still pass on `ApiSettings`): `test_postgres_settings_load_without_qdrant_key`: with only `postgres_password="pw"`, `PostgresSettings(_env_file=None)` succeeds and `not hasattr(settings, "qdrant_api_key")`.
  - `test_database.py`:
    - `test_url_carries_connection_fields`: settings with host `db`, port `6543`, db `app`, user `app`, password `p@ss/w:rd%` → `url.drivername == "postgresql+psycopg"`, `(url.host, url.port, url.database, url.username) == ("db", 6543, "app", "app")`, `url.password == "p@ss/w:rd%"`.
    - `test_url_never_renders_password`: `"p@ss/w:rd%" not in str(url)` and `not in repr(url)`.
    - `test_engine_pings_and_times_out`: monkeypatch `create_async_engine` inside `doctrace_api.persistence.database` with a recorder; `create_database_engine(settings)` passes the URL from `database_url(settings)`, `pool_pre_ping=True` and `connect_args={"connect_timeout": 5}`.
- [ ] **Step 2: Run** `uv run pytest packages/api/tests/test_settings.py packages/api/tests/persistence -v` → FAIL (`PostgresSettings` / `doctrace_api.persistence` not found).
- [ ] **Step 3: Add the dependencies** with the `uv add` command above; check that the lock resolves cp314 wheels for `greenlet`.
- [ ] **Step 4: Implement** the settings split and `database.py`.
- [ ] **Step 5: Run** the same command → PASS; then `uv run pytest` → the whole unit suite still passes, no warnings.

### Task 2: Schema: models, Alembic environment, initial revision

**Files:**
- Create: `packages/api/src/doctrace_api/persistence/models.py`; `packages/api/src/doctrace_api/persistence/migrations/env.py`, `script.py.mako`, `versions/<date>_<rev>_initial_schema.py`
- Modify: root `pyproject.toml`: `[tool.alembic]` (`script_location = "doctrace_api.persistence:migrations"`, `file_template = "%%(year)d_%%(month).2d_%%(day).2d_%%(rev)s_%%(slug)s"`, post-write hooks `ruff format` then `ruff check --fix` via `type = "exec"`); ruff per-file ignore `"**/migrations/**" = ["INP001"]`; coverage `omit` for `*/persistence/migrations/*` with a comment ("runs only against Postgres; covered by the integration tests")
- Test: `packages/api/tests/persistence/conftest.py`, `packages/api/tests/persistence/test_models.py`, `packages/api/tests/persistence/test_schema_integration.py`

**Interfaces:**
- Consumes: `PostgresSettings`, `database_url` (Task 1).
- Produces:
  - `models.py`: `NAMING_CONVENTION` (Global Constraints); `class Base(DeclarativeBase)` with `metadata = MetaData(naming_convention=NAMING_CONVENTION)`; `VERSION_STATUSES: tuple[str, ...] = ("queued", "processing", "indexed", "superseded", "failed")` (the status `CHECK` is built from it); `LIVE_VERSION_STATUSES = ("queued", "processing", "indexed")`; mapped classes `Document`, `DocumentVersion`, `Conversation`, `Turn`, `Citation` with tables `documents`, `document_versions`, `conversations`, `turns`, `citations` and exactly the columns and rules of the spec's Schema section. No relationships (YAGNI: the first query adds what it needs).
  - Constraint names the tests pin: `uq_documents_filename`, `uq_document_versions_document_id_version_number`, `ck_document_versions_version_number_positive`, `ck_document_versions_sha256_hex`, `ck_document_versions_size_bytes_positive`, `ck_document_versions_status_known`, `ck_document_versions_failure_reason_iff_failed`, `ck_document_versions_counts_non_negative`, `uq_document_versions_one_indexed_per_document` (partial unique index, `document_id WHERE status = 'indexed'`), `uq_document_versions_live_sha256` (partial unique index, `sha256 WHERE status IN (LIVE_VERSION_STATUSES)`), `uq_turns_conversation_id_position`, `ck_turns_position_positive`, `ck_turns_trace_id_hex`, `ck_turns_document_ids_not_empty`, `ck_citations_number_positive`, `ck_citations_page_range`, `ix_citations_document_id`, `pk_citations` (`turn_id`, `number`).
  - `env.py`: `target_metadata = Base.metadata`; `context.configure(..., compare_server_default=True)`; online mode uses `config.attributes["connection"]` when given (sync connection, used by tests and `migrate`), otherwise an async engine from `database_url(PostgresSettings())` with `NullPool` and `run_sync`. Offline mode is not supported (raise with a one-line message): nothing generates SQL scripts.
  - Test fixtures in `tests/persistence/conftest.py`: `alembic_config() -> Config` (programmatic, `script_location` as above); session fixture `test_database_url` that creates `doctrace_test_<uuid4 hex>` through a sync `postgresql+psycopg` engine on the `postgres` maintenance DB with `AUTOCOMMIT`, yields its URL, and drops it `WITH (FORCE)` afterwards; fixture `migrated_connection` that upgrades that DB to `head` once per session and yields a connection inside a transaction that is rolled back after each test.

- [ ] **Step 1: Write the failing unit test** `test_models.py::test_every_constraint_and_index_is_named`: for every table in `Base.metadata.sorted_tables`, every constraint and index has a `name` that starts with `pk_`, `fk_`, `uq_`, `ck_` or `ix_`; and `{t.name for t in sorted_tables} == {"documents", "document_versions", "conversations", "turns", "citations"}`.
- [ ] **Step 2: Write the failing integration tests** in `test_schema_integration.py` (all `@pytest.mark.integration`). Each rejection test inserts through `migrated_connection`, expects `sqlalchemy.exc.IntegrityError`, and asserts `error.value.orig.diag.constraint_name == <name>`:
  - `test_duplicate_filename_rejected` → `uq_documents_filename`
  - `test_duplicate_version_number_rejected` → `uq_document_versions_document_id_version_number`
  - `test_second_live_version_with_same_hash_rejected` → `uq_document_versions_live_sha256`
  - `test_same_hash_allowed_after_failed_or_superseded` (parametrized `failed` / `superseded`): insert succeeds
  - `test_revert_to_earlier_file_creates_new_version`: X (superseded, v1), Y (indexed, v2), X again (queued, v3) succeeds
  - `test_second_indexed_version_rejected` → `uq_document_versions_one_indexed_per_document`
  - `test_unknown_status_rejected` → `ck_document_versions_status_known`
  - `test_failure_reason_iff_failed` (parametrized: `failed` without reason, `indexed` with reason) → `ck_document_versions_failure_reason_iff_failed`
  - `test_malformed_sha256_rejected` (uppercase hex, 63 chars) → `ck_document_versions_sha256_hex`
  - `test_malformed_trace_id_rejected` → `ck_turns_trace_id_hex`
  - `test_empty_document_ids_rejected` → `ck_turns_document_ids_not_empty`
  - `test_duplicate_turn_position_rejected` → `uq_turns_conversation_id_position`
  - `test_invalid_page_range_rejected` (parametrized `(0, 1)`, `(3, 2)`) → `ck_citations_page_range`
  - `test_deleting_document_deletes_versions_and_keeps_citation_snapshot`: after `DELETE FROM documents`, no versions remain; the citation still has its `filename`, pages, `chunk_text`, with `document_id IS NULL`
  - `test_deleting_conversation_deletes_turns_and_citations`
  - `test_server_defaults`: a new version row has `UUID(id).version == 7`, `created_at` set, `status == "queued"`, `stage_durations_ms == {}`
  - `test_downgrade_to_base_and_back`: on a second throwaway DB, `upgrade head` → `downgrade base` leaves only `alembic_version` in `information_schema.tables` of `public` → `upgrade head` succeeds
  - `test_models_match_migrations`: `command.check(alembic_config)` against the migrated DB raises nothing. (Autogenerate doesn't compare `CHECK` constraints; the rejection tests above cover them.)
- [ ] **Step 3: Start Postgres only** `docker compose up -d --wait postgres`; run `uv run pytest -m integration packages/api/tests/persistence -v` and `uv run pytest packages/api/tests/persistence/test_models.py` → FAIL (no models, no migrations).
- [ ] **Step 4: Implement** `models.py`, then the Alembic environment (`env.py`, `script.py.mako` from Alembic's `async` template with the module docstring kept and `logging.fileConfig` removed).
- [ ] **Step 5: Generate the initial revision** `uv run alembic revision --autogenerate -m "initial schema"` against an empty database, then read and fix it by hand: partial index `postgresql_where`, server defaults (`uuidv7()`, `now()`, `'queued'`, `'{}'::jsonb`), and a `downgrade()` that drops everything in reverse order.
- [ ] **Step 6: Run** both commands from Step 3 → PASS. Then `uv run pytest` (unit, with coverage ≥ 90 %) → PASS. The `app` database itself is migrated in Task 3, not here.

### Task 3: `migrate` command, compose service, Makefile targets

**Files:**
- Create: `packages/api/src/doctrace_api/persistence/migrate.py`
- Modify: `compose.yaml`, `Makefile` (`.PHONY`, `migrate`, `migration`)
- Test: `packages/api/tests/persistence/test_migrate.py`, `packages/api/tests/persistence/test_schema_integration.py`

**Interfaces:**
- Consumes: `PostgresSettings`, `database_url`, `create_database_engine` (Task 1); the Alembic environment (Task 2).
- Produces:
  - `MIGRATIONS_LOCATION = "doctrace_api.persistence:migrations"`; `def alembic_config() -> Config` (programmatic, no file; the test fixture from Task 2 switches to this function); `async def upgrade_to_head(settings: PostgresSettings) -> None` (engine from `create_database_engine`, `async with engine.begin()` → `run_sync` with the connection in `config.attributes["connection"]`, `command.upgrade(config, "head")`, engine disposed in `finally`); `def main() -> None` (loads `PostgresSettings()`, calls `configure_logging(settings.log_level, settings.log_format)`, logs `migrations.started` / `migrations.finished` with the head revision, runs `asyncio.run(upgrade_to_head(settings))`); `if __name__ == "__main__": main()`.
  - `make migrate`: `uv run python -m doctrace_api.persistence.migrate`. `make migration message="..."`: `uv run alembic revision --autogenerate -m "$(message)"`, failing with a usage line when `message` is empty.

- [ ] **Step 1: Write the failing tests.**
  - `test_migrate.py::test_config_finds_the_initial_revision`: `ScriptDirectory.from_config(alembic_config()).get_current_head()` is not `None`, and `alembic_config().get_main_option("script_location") == MIGRATIONS_LOCATION`.
  - `test_migrate.py::test_migrate_fails_without_database_and_hides_password` (unit, no services): settings with `postgres_port=1`, password `s3cret-value`; `await upgrade_to_head(settings)` raises `sqlalchemy.exc.OperationalError`; with `caplog`/`capsys`, `"s3cret-value"` appears in no captured output.
  - `test_schema_integration.py::test_upgrade_at_head_is_a_no_op` (integration): `upgrade_to_head` twice on a throwaway DB; the `alembic_version` row is unchanged and no error is raised.
- [ ] **Step 2: Run** `uv run pytest packages/api/tests/persistence/test_migrate.py -v` → FAIL (module not found).
- [ ] **Step 3: Implement** `migrate.py`; point the Task 2 `alembic_config` fixture at it.
- [ ] **Step 4: Add the compose service.** Move the `api` build block into an `x-api-build` anchor used by both `api` and `migrate` (same `image: doctrace-api:local`, so compose never tries to pull it). `migrate`: `command: [python, -m, doctrace_api.persistence.migrate]`, `restart: "no"`, `<<: *hardening`, environment `DOCTRACE_POSTGRES_HOST: postgres`, `DOCTRACE_POSTGRES_PORT: 5432`, user and db from `.env` (same `:?` form as `api`), secret `postgres_password` only, no ports, no healthcheck (override the image's: `healthcheck: {disable: true}`), `depends_on: postgres: service_healthy`. `api.depends_on` gains `migrate: {condition: service_completed_successfully}`.
- [ ] **Step 5: Add the Makefile targets** and `make help` lines.
- [ ] **Step 6: Run** the unit tests → PASS; `make up` → every service healthy, `docker compose ps -a migrate` shows `Exited (0)`; `make up` again → `docker compose logs migrate` shows no "Running upgrade" line the second time; `make migrate` on the host → exits 0; `uv run pytest -m integration packages/api/tests/persistence -v` → PASS.

### Task 4: Engine in the API: readiness through it, SQL spans, import contract

**Files:**
- Modify: `packages/api/src/doctrace_api/persistence/database.py`, `packages/api/src/doctrace_api/readiness/checks.py`, `packages/api/src/doctrace_api/readiness/wiring.py`, `packages/api/src/doctrace_api/app.py`, root `pyproject.toml` (import-linter)
- Test: `packages/api/tests/readiness/test_checks.py`, `packages/api/tests/test_readiness_integration.py`, `packages/api/tests/persistence/test_database.py`

**Interfaces:**
- Consumes: `create_database_engine` (Task 1).
- Produces:
  - `database.py`: `@asynccontextmanager async def open_database_engine(settings: PostgresSettings, tracer_provider: TracerProvider) -> AsyncGenerator[AsyncEngine]`: creates the engine, `SQLAlchemyInstrumentor().instrument(engine=engine.sync_engine, tracer_provider=tracer_provider)`, yields; on exit `SQLAlchemyInstrumentor().uninstrument()` then `await engine.dispose()` (both in `finally`).
  - `PostgresCheck(engine: AsyncEngine)`: `name = "postgres"`; `check()` runs `SELECT 1` on `engine.connect()`; any `sqlalchemy.exc.SQLAlchemyError` → `DependencyUnavailableError(type(error).__name__)`.
  - `open_dependency_checks(settings: ApiSettings, engine: AsyncEngine)`.
  - `create_app` lifespan: `async with open_database_engine(resolved_settings, active_tracer_provider) as engine, checks_context(engine) as checks:` (injected `readiness_checks` still bypass the real checks; the engine is still opened: it connects lazily, so unit tests need no Postgres).
  - Import contract, appended to the root `pyproject.toml` with `include_external_packages = true` at the top level: `name = "Database libraries stay in persistence"`, `type = "protected"`, `protected_modules = ["sqlalchemy", "alembic", "opentelemetry.instrumentation.sqlalchemy"]`, `allowed_importers = ["doctrace_api.persistence", "doctrace_api.readiness"]` (`app.py` gets the engine from the context manager and never names its type). `broken_contract_guidance`: "Query the database from doctrace_api.persistence; other modules receive what it returns." Check that the existing contracts still pass with external packages included.

- [ ] **Step 1: Write the failing tests.**
  - `test_checks.py::test_postgres_check_unreachable_hides_credentials` (rewrite): `PostgresCheck(create_database_engine(settings))` with port `1` and password `s3cret-value` → reason `"OperationalError"`, password not in `str(error.value)`; dispose the engine.
  - `test_database.py::test_lifespan_disposes_engine`: inside `open_database_engine(settings, TracerProvider())` the engine is yielded; after exit, `engine.pool.checkedout() == 0` and a second `open_database_engine` call works (no "already instrumented" skip: assert `SQLAlchemyInstrumentor().is_instrumented_by_opentelemetry` is `False` after exit).
  - `test_readiness_integration.py::test_sql_spans_in_two_consecutive_lifespans` (integration): twice in a row, `create_app(ApiSettings(), tracer_provider=<provider with InMemorySpanExporter>)` in a `TestClient`, `GET /health/ready` → 200, and the exported spans include one whose name starts with `SELECT` (statement span) parented under the request; no span attribute value contains the Postgres password.
- [ ] **Step 2: Run** `uv run pytest packages/api/tests -v` → the new tests FAIL.
- [ ] **Step 3: Implement** `open_database_engine`, the new `PostgresCheck`, the wiring and lifespan changes.
- [ ] **Step 4: Add the import contract**; run `make imports` → all contracts kept. Temporarily add `import sqlalchemy` to `routes/health.py`, see `make imports` fail with the guidance text, remove it.
- [ ] **Step 5: Run** `uv run pytest` (unit) → PASS with ≥ 90 % coverage; `make up && make test-integration` → PASS.

### Task 5: Docs and acceptance

**Files:**
- Modify: `docs/STACK.md` (tooling table: `Database access | SQLAlchemy 2.1 ORM (async, psycopg 3) + Alembic migrations, applied by the one-shot migrate service`; code layout paragraph mentions `doctrace_api.persistence`), `CLAUDE.md` (commands: `make migrate`, `make migration message="..."`), `.env.example` (comment on the Postgres block: also read by the `migrate` service), `.env` (no key changes)

- [ ] **Step 1: Update the docs** listed above.
- [ ] **Step 2: Run the spec's acceptance list** on a fresh volume: `docker compose down -v && make up` (acceptance 2), `docker compose exec postgres psql -U app -d app -c '\dt'` lists the five tables and `alembic_version` (3), `make migrate` no-op (4), `make test-integration` then `docker compose exec postgres psql -U app -d postgres -Atc "SELECT count(*) FROM pg_database WHERE datname LIKE 'doctrace_test_%'"` → `0` (5), `make check` (1). Record each command's result for the hand-over.

## After approval

Work sits uncommitted on `task/03-app-database` (fresh from `main`). Logical commits (each passes the commit hooks; push runs `make check`):
1. `feat(api): split postgres settings and add database engine factory`: `settings.py`, `persistence/__init__.py`, `persistence/database.py`, their tests, `packages/api/pyproject.toml`, `uv.lock`
2. `feat(api): add app schema and initial migration`: `models.py`, `migrations/`, `migrate.py`, persistence tests, root `pyproject.toml` (alembic, ruff, coverage)
3. `build: run migrations before the api starts`: `compose.yaml`, `Makefile`
4. `feat(api): check readiness through the engine and trace sql`: `readiness/`, `app.py`, their tests, import contract in root `pyproject.toml`
5. `docs: add app database spec and plan, update stack and commands`: `docs/`, `CLAUDE.md`, `.env.example`

`uv.lock` and the root `pyproject.toml` exist only in their final form, so earlier commits aren't each buildable alone; the PR head is.

Push, open a non-draft PR, and report the link. Never merge until told. After the author merges it: `git switch main && git pull`, delete `task/03-app-database` locally and on the remote, then tick task 3 in `docs/PROGRESS.md` on `main` (`docs: mark task 3 done`) and push.
