# Compose Stack Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Project overrides (CLAUDE.md wins over the skills):** make **no commits** while developing. There are no per-task commit steps. Load the `clean-code` skill before writing production code (`src/`). No per-task review: when all tasks are done, run `/clean-code:review <changed files> --fix` until the verdict is `approve`, then `make check`, then present for the author's review. Commits, push and PR happen only after approval (see "After approval").

**Goal:** `docker compose up -d` runs `api`, `ui`, `ollama` (+ one-shot `ollama-init`), `qdrant` and `postgres`, all healthy, offline after the first model pull, with an API readiness endpoint that reports each dependency.

**Architecture:** The API gains `ApiSettings` (connection settings + two secrets) and a small `readiness` package: one `DependencyCheck` Protocol, two implementations (HTTP endpoint, Postgres `SELECT 1`), and a probe that runs them concurrently under a timeout, each in its own span. Images are multi-stage uv builds copying a non-editable venv into a slim runtime. Compose wires services by health, passes secrets as files, and binds every port to loopback.

**Tech Stack (verified 2026-12-21):** httpx2 2.18.1 (moves from dev to `doctrace-api` runtime) · psycopg[binary] 3.3.10 (cp314 manylinux wheel exists) · hadolint-py 2.17.0.0 (dev) · images: `python:3.14.10-slim-trixie@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604` · `ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f` · `postgres:18.7-trixie@sha256:5bf055c7e002b432aea71501b03b09c53097f68e4456a87529efb48637fae579` · `qdrant/qdrant:v1.20.4-unprivileged@sha256:da8c67842e3d12bf4c553f43187e5777a23eaa73a40ed9014a14f6d7198a048c` (runs as uid 1000, has bash) · `ollama/ollama:0.40.25@sha256:d77166071334b4e4f1047054cbf9492e444b2d34dcd4b4dea571ef3aeeed896d`. Ollama tags `qwen3.5:9b` and `qwen3-embedding:0.6b` exist on the registry.

**Spec:** [`docs/superpowers/specs/2026-12-21-compose-stack-design.md`](../specs/2026-12-21-compose-stack-design.md)

## Global Constraints

- Every dependency pinned exactly (`==`) via `uv add` / `uv remove`; never hand-edit `uv.lock`.
- Every image pinned as `tag@sha256:digest` (values above). Never `latest`.
- Every published port bound to `127.0.0.1`: api 8000, ui 8501, postgres 5432, qdrant 6333, ollama 11434. Qdrant gRPC (6334) not published.
- Secrets: `DOCTRACE_POSTGRES_PASSWORD` and `DOCTRACE_QDRANT_API_KEY`, passed as Compose secrets with `target: doctrace_postgres_password` / `doctrace_qdrant_api_key`; never in `environment:`, image layers, or `docker inspect`.
- Offline at runtime: `ollama pull` only for missing models; `QDRANT__TELEMETRY_DISABLED=true`; Streamlit `--browser.gatherUsageStats false`.
- Model names: `DOCTRACE_LLM_MODEL=qwen3.5:9b`, `DOCTRACE_EMBEDDING_MODEL=qwen3-embedding:0.6b`, defined only in `.env` / `.env.example`.
- Database user and name `app` / `app`. Health timeout default `2.0` s per dependency.
- Our images run as a non-root user; logs `DOCTRACE_LOG_FORMAT=json`; exec-form `CMD`.
- `.env` mirrors `.env.example` key for key; update both in the same edit.
- Vendor SDKs (`qdrant_client`, `ollama`) are not added: Ollama and Qdrant are reached over plain HTTP with httpx2.

## Review Focus

1. A dependency that **accepts the connection but never answers** (hung Qdrant, stopped Postgres container behind a published port): readiness must still answer within the timeout budget and report `timeout` for that one, the others with their real status. Test in Task 2 (hanging fake) and Task 6 (stop `qdrant` and time the request).
2. **Wrong Qdrant API key** (`.env` edited after the stack was started): `/readyz` doesn't need a key, so readiness would say ok while every real call fails with 401. The Qdrant check therefore hits an authenticated endpoint (`GET /collections`), so a bad key reports `HTTP 401`. Test in Task 3.
3. **Error text leaking credentials:** psycopg's error messages can contain the connection string. Readiness reports only the exception type name / HTTP status. Test in Task 3 asserts the password never appears in the report.
4. **Second `up` with no network:** `ollama-init` must not call the registry. Verified in Task 6 (acceptance 3).
5. **Host run without `/run/secrets`** (`make run-api`, pytest): settings must load from `.env` with no warning (pytest turns warnings into errors). Test in Task 1.

---

### Task 1: API settings with secrets

**Files:**
- Create: `packages/api/src/doctrace_api/settings.py`
- Modify: `.env.example`, `.env` (local, never committed), root `pyproject.toml` (tests per-file ignores: add `S105`, `S106`: fake credentials in tests)
- Test: `packages/api/tests/test_settings.py`

**Interfaces:**
- Consumes: `doctrace_core.settings.CoreSettings` (env prefix `DOCTRACE_`, `.env`, frozen).
- Produces: `class ApiSettings(CoreSettings)` with fields
  `ollama_url: HttpUrl = "http://127.0.0.1:11434"`, `qdrant_url: HttpUrl = "http://127.0.0.1:6333"`, `qdrant_api_key: SecretStr` (required), `postgres_host: str = "127.0.0.1"`, `postgres_port: int = 5432`, `postgres_db: str = "app"`, `postgres_user: str = "app"`, `postgres_password: SecretStr` (required), `health_timeout_seconds: PositiveFloat = 2.0`.
  `model_config` adds `secrets_dir=CONTAINER_SECRETS_DIR if CONTAINER_SECRETS_DIR.is_dir() else None` with `CONTAINER_SECRETS_DIR = Path("/run/secrets")` and a one-line comment on why (host runs and tests have no such dir; pydantic-settings warns, pytest errors).

- [ ] **Step 1: Write the failing tests** in `packages/api/tests/test_settings.py`:
  - `test_defaults_point_at_loopback`: with only the two secrets passed as init kwargs and `_env_file=None`: `str(s.ollama_url) == "http://127.0.0.1:11434/"`, `s.postgres_host == "127.0.0.1"`, `s.health_timeout_seconds == 2.0`.
  - `test_secrets_are_required`: `ApiSettings(_env_file=None)` raises `ValidationError` naming `qdrant_api_key` and `postgres_password`.
  - `test_secrets_read_from_secrets_dir(tmp_path)`: files `doctrace_postgres_password` and `doctrace_qdrant_api_key` in `tmp_path`, `ApiSettings(_env_file=None, _secrets_dir=tmp_path)` → `get_secret_value()` equals file contents.
  - `test_secrets_never_render`: `"hunter2" not in repr(settings)` and `not in str(settings.model_dump())`.
  - An autouse fixture clears every `DOCTRACE_*` variable this class reads.
- [ ] **Step 2: Run** `uv run pytest packages/api/tests/test_settings.py -v` → FAIL (module not found).
- [ ] **Step 3: Implement** `ApiSettings` as above.
- [ ] **Step 4: Run** the same command → PASS, with no warnings (the suite has `filterwarnings = error`, so this also covers Review Focus 5).
- [ ] **Step 5: Document the variables.** In `.env.example`, add the section below with one comment line per variable, in this order: `DOCTRACE_OLLAMA_URL`, `DOCTRACE_QDRANT_URL`, `DOCTRACE_QDRANT_API_KEY=` (empty; "required; generate with `openssl rand -hex 32`"), `DOCTRACE_POSTGRES_HOST`, `DOCTRACE_POSTGRES_PORT`, `DOCTRACE_POSTGRES_DB`, `DOCTRACE_POSTGRES_USER`, `DOCTRACE_POSTGRES_PASSWORD=` (empty; required; plus "applied only when the postgres_data volume is first created; to change it later run `ALTER USER app PASSWORD …` in the container or remove the volume with `docker compose down -v`, which deletes all data"), `DOCTRACE_HEALTH_TIMEOUT_SECONDS`, `DOCTRACE_LLM_MODEL=qwen3.5:9b`, `DOCTRACE_EMBEDDING_MODEL=qwen3-embedding:0.6b`. Copy every key into `.env`, filling both secrets with `openssl rand -hex 32` values.

### Task 2: Readiness probe

**Files:**
- Create: `packages/api/src/doctrace_api/readiness/__init__.py` (empty), `readiness/probe.py`
- Test: `packages/api/tests/readiness/test_probe.py`

**Interfaces:**
- Produces (all in `doctrace_api.readiness.probe`):
  - `class DependencyUnavailableError(Exception)`: carries `reason: str`, a short text that's safe to show (no credentials).
  - `class DependencyCheck(Protocol)`: `name: str` (read-only property); `async def check(self) -> None` raises `DependencyUnavailableError` on failure.
  - `type DependencyState = Literal["ok", "unavailable"]`
  - `class DependencyStatus(BaseModel)`: `status: DependencyState`, `latency_ms: float`, `error: str | None = None`.
  - `class ReadinessReport(BaseModel)`: `status: DependencyState`, `dependencies: dict[str, DependencyStatus]`. `status` is `"ok"` only if every dependency is.
  - `async def check_readiness(checks: Sequence[DependencyCheck], timeout_seconds: float, tracer: Tracer) -> ReadinessReport`: runs all checks concurrently (`asyncio.TaskGroup`), each inside `asyncio.timeout(timeout_seconds)` and its own span `readiness.<name>` (status ERROR and attribute `readiness.error` on failure); latency from `time.perf_counter`. `TimeoutError` → `error="timeout"`; `DependencyUnavailableError` → `error=reason`. Any other exception propagates (it's a bug, not an outage).

- [ ] **Step 1: Write the failing tests** with small fake checks (`OkCheck`, `FailingCheck(reason)`, `HangingCheck` that awaits `asyncio.Event().wait()`), run with `@pytest.mark.anyio` (anyio's plugin is already installed via FastAPI; add `anyio_backend` fixture returning `"asyncio"` in `packages/api/tests/conftest.py`):
  - `test_all_ok`: report status `"ok"`, every dependency `"ok"`, `error is None`.
  - `test_one_failing_names_it`: `FailingCheck("HTTP 503")` named `qdrant` → report `"unavailable"`, `dependencies["qdrant"].error == "HTTP 503"`, others `"ok"`.
  - `test_hanging_check_times_out_within_budget`: `timeout_seconds=0.1`, one hanging + one ok → whole call takes `< 0.5` s, hanging reports `error == "timeout"`, the other `"ok"`.
  - `test_checks_run_concurrently`: three checks each sleeping 0.1 s finish in `< 0.25` s total.
  - `test_each_check_gets_a_span`: in-memory exporter → spans named `readiness.ollama`, `readiness.qdrant`, `readiness.postgres`; the failing one has status ERROR.
  - `test_unexpected_exception_propagates`: a check raising `RuntimeError` → `check_readiness` raises (an `ExceptionGroup` containing it, since TaskGroup wraps exceptions; assert with `pytest.RaisesGroup`).
- [ ] **Step 2: Run** `uv run pytest packages/api/tests/readiness -v` → FAIL.
- [ ] **Step 3: Implement** `probe.py` per the interface.
- [ ] **Step 4: Run** → PASS.

### Task 3: HTTP and Postgres checks

**Files:**
- Create: `packages/api/src/doctrace_api/readiness/checks.py`
- Modify: `packages/api/pyproject.toml` via `uv add --package doctrace-api httpx2==2.18.1 "psycopg[binary]==3.3.10"`; root dev group via `uv remove --dev httpx2` (now a runtime dep of the API, still available to tests).
- Test: `packages/api/tests/readiness/test_checks.py`

**Interfaces:**
- Consumes: `DependencyCheck`, `DependencyUnavailableError` (Task 2); `ApiSettings` (Task 1).
- Produces (in `doctrace_api.readiness.checks`):
  - `class HttpEndpointCheck`: `__init__(self, name: str, client: httpx2.AsyncClient, path: str)`. `check()` sends `GET path`; non-2xx → `DependencyUnavailableError(f"HTTP {status}")`; `httpx2.TransportError` → `DependencyUnavailableError(type(exc).__name__)` (e.g. `ConnectError`).
  - `class PostgresCheck`: `__init__(self, settings: ApiSettings)`. `check()` opens `psycopg.AsyncConnection.connect(host=…, port=…, dbname=…, user=…, password=settings.postgres_password.get_secret_value())` as an async context manager and runs `SELECT 1`; `psycopg.Error` → `DependencyUnavailableError(type(exc).__name__)`. Never include `str(exc)`: psycopg messages can contain the connection details (Review Focus 3).
  - Paths fixed in Task 4's wiring: Ollama `"/api/version"`, Qdrant `"/collections"` (an authenticated endpoint, so a wrong key shows as `HTTP 401`; Review Focus 2).

- [ ] **Step 1: Write the failing tests:**
  - `test_http_check_ok`: `httpx2.MockTransport` returning 200 for `/api/version` → `check()` returns `None`; the handler saw the request path.
  - `test_http_check_reports_status`: transport returns 401 → `DependencyUnavailableError` with `reason == "HTTP 401"`.
  - `test_http_check_reports_transport_error`: handler raises `httpx2.ConnectError("refused")` → `reason == "ConnectError"`.
  - `test_postgres_check_unreachable_hides_credentials`: settings with `postgres_port=1` and password `"s3cret-value"` → raises `DependencyUnavailableError`, `reason == "OperationalError"`, and `"s3cret-value" not in reason`.
- [ ] **Step 2: Run** `uv run pytest packages/api/tests/readiness/test_checks.py -v` → FAIL.
- [ ] **Step 3: Implement** both classes.
- [ ] **Step 4: Run** → PASS.

### Task 4: Health routes and wiring

**Files:**
- Create: `packages/api/src/doctrace_api/readiness/wiring.py`
- Modify: `packages/api/src/doctrace_api/routes/health.py`, `packages/api/src/doctrace_api/app.py`, `packages/api/tests/test_health.py` (paths → `/health/live`, `CoreSettings` → `ApiSettings` with test secrets), `docs/DESIGN.md` (API list: `GET /health/live` · `GET /health/ready (checks Ollama, Qdrant, Postgres)`)
- Test: `packages/api/tests/test_health.py`, `packages/api/tests/test_readiness_integration.py`

**Interfaces:**
- Consumes: Tasks 1–3.
- Produces:
  - `wiring.py`: `@asynccontextmanager async def open_dependency_checks(settings: ApiSettings) -> AsyncIterator[list[DependencyCheck]]`: opens two `httpx2.AsyncClient`s (Ollama: `base_url=settings.ollama_url`; Qdrant: `base_url=settings.qdrant_url`, header `api-key`), yields `[HttpEndpointCheck("ollama", …, "/api/version"), HttpEndpointCheck("qdrant", …, "/collections"), PostgresCheck(settings)]`, closes the clients on exit.
  - `create_app(settings: ApiSettings | None = None, tracer_provider: TracerProvider | None = None, readiness_checks: Sequence[DependencyCheck] | None = None) -> FastAPI`. Its lifespan stores on `app.state`: `readiness_checks` (injected ones, or from `open_dependency_checks`), `health_timeout_seconds`, and `tracer` (from the active provider).
  - Routes: `GET /health/live` → `HealthResponse(status="ok")` (the old `/health` handler, renamed path); `GET /health/ready` → `ReadinessReport`, HTTP 503 when `status == "unavailable"`; logs one `readiness_checked` event with `status` and the names of unavailable dependencies.

- [ ] **Step 1: Update and extend** `test_health.py` (all clients via `with TestClient(app) as client:` so the lifespan runs):
  - existing tests moved to `/health/live`, still asserting one server span whose trace id matches the log.
  - `test_ready_all_ok`: injected fake ok checks → 200, body `status == "ok"` with all names.
  - `test_ready_one_down_returns_503`: fake failing `qdrant` → 503, `dependencies.qdrant.error` set.
  - `test_ready_with_real_wiring_and_nothing_running`: no injected checks, settings pointing at `127.0.0.1:1` for all three, `health_timeout_seconds=1.0` → 503 with all three `unavailable`, response in `< 2` s. Covers `wiring.py` without services.
  - `test_old_health_path_is_gone`: `GET /health` → 404.
- [ ] **Step 2: Write** `test_readiness_integration.py` (`@pytest.mark.integration`): `ApiSettings()` (reads `.env`), `create_app(settings)` in a `TestClient`, `GET /health/ready` → 200 and all three `ok`.
- [ ] **Step 3: Run** `uv run pytest packages/api -v` → new tests FAIL.
- [ ] **Step 4: Implement** `wiring.py`, routes and `create_app` changes; update `docs/DESIGN.md`.
- [ ] **Step 5: Run** `make test` → PASS, coverage ≥ 90 %. `make typecheck imports` → clean.

### Task 5: Images

**Files:**
- Create: `packages/api/Dockerfile`, `packages/ui/Dockerfile`, `.dockerignore`
- Modify: root dev group `uv add --dev hadolint-py==2.17.0.0`; `Makefile` (`lint` runs `uv run hadolint packages/api/Dockerfile packages/ui/Dockerfile`); `.pre-commit-config.yaml` (local hook `hadolint`, `entry: uv run hadolint`, `language: system`, `files: Dockerfile$`); `docs/STACK.md` tooling table (Containers row: tag+digest pins, hadolint).

Decisions:
- `.dockerignore` is an allow-list: `*` then `!pyproject.toml`, `!uv.lock`, `!.python-version`, `!packages/*/pyproject.toml`, `!packages/*/src`.
- Builder stage: `FROM python:3.14.10-slim-trixie@sha256:… AS builder`; `COPY --from=ghcr.io/astral-sh/uv:0.14.0@sha256:… /uv /bin/uv`; `ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0`; `WORKDIR /app`; copy root `pyproject.toml`, `uv.lock` and **every** member's `pyproject.toml` (the workspace lock needs all three), then `RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-install-workspace --package <app>`; then copy `packages/core/src` and `packages/<app>/src` and run `uv sync --locked --no-dev --no-editable --package <app>`.
- Runtime stage: same base by digest; `groupadd`/`useradd` `doctrace` with UID/GID `10001`, no home login shell; `COPY --from=builder --chown=root:root /app/.venv /app/.venv` (read-only to the app user); `ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 DOCTRACE_LOG_FORMAT=json`; `USER 10001:10001`; `EXPOSE`; `HEALTHCHECK` with `python -c` + `urllib.request` (timeout 3 s); exec-form `CMD`.
- api `CMD ["uvicorn", "doctrace_api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]`; healthcheck URL `http://127.0.0.1:8000/health/live`.
- ui `CMD ["streamlit", "run", "/app/.venv/lib/python3.14/site-packages/doctrace_ui/app.py", "--browser.gatherUsageStats", "false", "--server.headless", "true", "--server.address", "0.0.0.0", "--server.port", "8501"]`; healthcheck URL `http://127.0.0.1:8501/_stcore/health`.

- [ ] **Step 1:** `uv run hadolint --version` prints `2.17.0`.
- [ ] **Step 2: Write** both Dockerfiles and `.dockerignore`; `make lint` → clean (no hadolint findings, no ignores).
- [ ] **Step 3: Build:** `docker build -f packages/api/Dockerfile -t doctrace-api:dev .` and the same for ui → succeed.
- [ ] **Step 4: Verify the images:** `docker run --rm doctrace-api:dev id -u` → `10001`; `docker run --rm doctrace-api:dev python -c "import doctrace_api, doctrace_core"` → exit 0 (proves the non-editable install); `docker run --rm doctrace-ui:dev python -c "import pathlib; assert pathlib.Path('/app/.venv/lib/python3.14/site-packages/doctrace_ui/app.py').is_file()"` → exit 0; `docker history --no-trunc doctrace-api:dev | grep -ci -e password -e api_key` → `0`.

### Task 6: Compose stack, model init, Makefile, docs

**Files:**
- Create: `compose.yaml`, `compose.cpu.yaml`, `docker/ollama/pull-models.sh`, `docker/qdrant/start.sh`
- Modify: `Makefile`, `CLAUDE.md` (Commands), `docs/STACK.md` (Services table: image tags as pinned; Notes: `qdrant` runs the unprivileged image)

Decisions:
- **Secrets** (top level): `postgres_password: {environment: DOCTRACE_POSTGRES_PASSWORD}`, `qdrant_api_key: {environment: DOCTRACE_QDRANT_API_KEY}`. Services mount them with `target: doctrace_postgres_password` / `doctrace_qdrant_api_key`.
- **Every service:** `restart: unless-stopped` (init: `"no"`), `security_opt: [no-new-privileges:true]`; `cap_drop: [ALL]` on `api`, `ui`, `qdrant`, `ollama` (not `postgres`: its entrypoint needs to chown and switch user). Ports per Global Constraints.
- **postgres:** `POSTGRES_USER=app`, `POSTGRES_DB=app`, `POSTGRES_PASSWORD_FILE=/run/secrets/doctrace_postgres_password`; volume `postgres_data:/var/lib/postgresql` (Postgres 18's image moved `PGDATA` under a versioned subdirectory: mount the parent, per the image docs); healthcheck `pg_isready -h 127.0.0.1 -U app -d app`.
- **qdrant:** `entrypoint: ["bash", "/doctrace/start.sh"]` with `docker/qdrant/start.sh` mounted read-only. The script does `export QDRANT__SERVICE__API_KEY="$(< /run/secrets/doctrace_qdrant_api_key)"` and then `exec`s the image's original entrypoint (read it with `docker image inspect` and use it as is). This keeps the key out of `docker inspect`. `QDRANT__TELEMETRY_DISABLED=true`. Volume `qdrant_data:/qdrant/storage`. Healthcheck: `bash -c` opening `/dev/tcp/127.0.0.1/6333`, sending `GET /readyz HTTP/1.0`, and grepping `200`.
- **ollama:** GPU reservation (`deploy.resources.reservations.devices: [{driver: nvidia, count: 1, capabilities: [gpu]}]`); volume `ollama_models:/root/.ollama`; healthcheck `ollama list`; `start_period` 30 s. Runs as root: the official image has no non-root user. Note this in a one-line comment, mitigated by `cap_drop`, `no-new-privileges` and the loopback-only port.
- **ollama-init:** same image, `entrypoint: ["sh", "/doctrace/pull-models.sh"]`, `OLLAMA_HOST=ollama:11434`, `DOCTRACE_LLM_MODEL: ${DOCTRACE_LLM_MODEL:?set it in .env}` (same for the embedding model), `depends_on: ollama: {condition: service_healthy}`.
- **pull-models.sh** (POSIX `sh`, `set -eu`): for each model, `ollama show "$m" >/dev/null 2>&1` → log `"$m present, skipping"`, else log `"pulling $m"` and run `ollama pull "$m"`. On failure it exits non-zero with `"failed to pull $m"`.
- **api:** `build: {context: ., dockerfile: packages/api/Dockerfile}`, `image: doctrace-api:local`; environment `DOCTRACE_OLLAMA_URL=http://ollama:11434`, `DOCTRACE_QDRANT_URL=http://qdrant:6333`, `DOCTRACE_POSTGRES_HOST=postgres`, `DOCTRACE_HEALTH_TIMEOUT_SECONDS: ${DOCTRACE_HEALTH_TIMEOUT_SECONDS:?…}`; both secrets; `depends_on`: postgres + qdrant `service_healthy`, ollama-init `service_completed_successfully`.
- **ui:** build like api; `depends_on: api: {condition: service_healthy}`.
- **compose.cpu.yaml:** only `services.ollama.deploy.resources.reservations.devices: !reset []`.
- **Makefile:** `up` = `docker compose up -d --build --wait`; `up-cpu` = `docker compose -f compose.yaml -f compose.cpu.yaml up -d --build --wait`; `down` = `docker compose down`; `logs` = `docker compose logs -f`. `lint` gains `docker compose --env-file .env.example config --quiet` and the same with the cpu override (validates against the documented template, so it runs without a local `.env`, as CI will).
- **CLAUDE.md:** Commands list gains `make up`, `make up-cpu`, `make down`, `make logs`; the raw `docker compose up` lines become those targets.

- [ ] **Step 1: Write** the files above; `make lint` → clean.
- [ ] **Step 2: Check the NVIDIA runtime:** `docker info | grep -i nvidia`. If missing, ask the author to run `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker` (it needs sudo). Meanwhile, use `make up-cpu` for the steps below.
- [ ] **Step 3: First start:** `make up` (or `up-cpu`) → exits 0; `docker compose ps` shows every long-running service `healthy` and `ollama-init` `Exited (0)`; its logs show `pulling` for both models. If `--wait` fails because a one-shot container exited, check Compose v5's `--wait` behaviour and fix that; don't drop `--wait`.
- [ ] **Step 4: Readiness:** `curl -s 127.0.0.1:8000/health/ready` → 200, three `ok`. `docker compose stop qdrant`, then `time curl -s -o /dev/null -w '%{http_code}' 127.0.0.1:8000/health/ready` → `503` in under 3 s, body names `qdrant`. `docker compose start qdrant`.
- [ ] **Step 5: Offline restart** (acceptance 3): `docker compose down`, cut the network (`nmcli networking off`, or ask the author to disconnect), `docker compose up -d --no-build --wait` → healthy; `docker compose logs ollama-init` shows `present, skipping` twice. Reconnect.
- [ ] **Step 6: Hardening checks:** `docker compose exec api id -u` → `10001` (same for `ui`); `docker inspect $(docker compose ps -q) | grep -c -e "$DOCTRACE_POSTGRES_PASSWORD" -e "$DOCTRACE_QDRANT_API_KEY"` (values from `.env`) → `0`; `ss -tlnp | grep -E ':(5432|6333|11434|8000|8501) '` shows only `127.0.0.1` binds; `docker compose config | grep TELEMETRY_DISABLED` → present; `curl 127.0.0.1:8501` → 200.
- [ ] **Step 7: Integration tests:** `make test-integration` → PASS.
- [ ] **Step 8: Gate:** `make check` → PASS.

## After approval

Work sits uncommitted on `task/02-compose-stack` (fresh from `main`). Logical commits (each passes the commit hooks; push runs `make check`):
1. `feat(api): add settings with connection secrets`: `packages/api/src/doctrace_api/settings.py`, its test, `.env.example`, root `pyproject.toml`
2. `feat(api): split health into liveness and readiness`: `readiness/`, routes, `app.py`, tests, `packages/api/pyproject.toml`, `uv.lock`, `docs/DESIGN.md`
3. `build: add api and ui images`: Dockerfiles, `.dockerignore`, hadolint in the dev group, `Makefile` lint, `.pre-commit-config.yaml`
4. `build: add compose stack with model init`: `compose*.yaml`, `docker/`, `Makefile` targets
5. `docs: add compose stack spec and plan, update stack and commands`: `docs/`, `CLAUDE.md`

`uv.lock` and the `Makefile` exist only in their final form, so earlier commits aren't each buildable alone; the PR head is.

Push, open a non-draft PR, and report the link. Never merge until told. After the author merges it: `git switch main && git pull`, delete `task/02-compose-stack` locally and on the remote, then tick task 2 in `docs/PROGRESS.md` on `main` (`docs: mark task 2 done`) and push.
