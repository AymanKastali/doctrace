# Task 2 — Compose stack: design

Date: 2026-12-21 · Parent design: [`docs/DESIGN.md`](../../DESIGN.md) · Stack: [`docs/STACK.md`](../../STACK.md)
· Previous task: [foundation](2026-12-21-foundation-design.md)

## Intent

Bring up the whole runtime with one `docker compose up -d`: the API and UI as
real images, next to Ollama, Qdrant and Postgres, with the Ollama models pulled
once and never again. Each service reports its own health, so that the API can
report the health of everything it depends on. After this task, every later
task can rely on the services being up and reachable, both from containers and
from `make run-api` on the host.

## Goals

1. Production-grade images for `api` and `ui`: multi-stage uv builds, non-root,
   healthchecks, pinned base images.
2. `compose.yaml` with `api`, `ui`, `ollama`, `ollama-init`, `qdrant`,
   `postgres`: pinned images, named volumes, healthchecks, startup ordering,
   least-privilege networking, secrets kept out of the image and the compose file.
3. A one-shot, idempotent model init step that pulls the two Ollama models
   (chat and embedding) on the first run and touches the network never again.
4. GPU by default; `compose.cpu.yaml` override for machines without NVIDIA.
5. API health split into **liveness** and **readiness**; readiness checks
   Ollama, Qdrant and Postgres concurrently and reports each one.
6. Container files are linted and validated as part of `make check`.

## Non-goals (this task)

- Hugging Face model downloads (Docling layout models, fastembed BM25,
  bge-reranker, Prompt Guard 2). Each is added to the init step by the task
  that installs the library using it (4, 5, 7, 10); the Python libraries that
  download them aren't installed yet. Prompt Guard's HF token therefore arrives
  in task 7.
- The Postgres schema and migrations (task 3). Only the empty `app` database
  exists after this task.
- The `langfuse` database and the Langfuse services (task 16).
- Ollama tuning (`num_ctx`, keep-alive, loaded-model count): set by the tasks
  that call the models (5, 11), once they can be measured.
- UI → API calls (task 14), so no API URL setting for the UI yet.
- Building images in CI (task 21).

## Anti-goals

- Any network access after the first `up` (models re-pulled or re-checked
  against the registry on every start).
- A secret in an image layer, in `compose.yaml`, or in `docker inspect`
  environment output.
- A service port reachable from anything other than the host's loopback.
- `latest` or unpinned image tags.
- Readiness that hangs when a dependency hangs.

## Preconditions (author, once)

- `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`.
  At the moment `docker info` lists only `runc`. The README documents this
  step (task 20); until then, `compose.cpu.yaml` works without it.

## Design

### Images (`api`, `ui`)

One `Dockerfile` per app (`packages/api/Dockerfile`, `packages/ui/Dockerfile`),
build context the repo root, with a root `.dockerignore` (excludes `.venv`,
caches, `.git`, `.env`, docs, tests).

- **Builder stage:** the official uv image copied into a pinned
  `python:3.14.10-slim` base. Install deps first (`uv sync --locked --no-dev
  --no-install-workspace --package <app>`) for layer caching, then the
  workspace sources (`uv sync --locked --no-dev --no-editable --package <app>`).
  `--no-editable` is required: an editable install only points back at
  `/app/packages/…`, which the runtime stage doesn't copy. Use a uv cache
  mount, `UV_COMPILE_BYTECODE=1` and `UV_LINK_MODE=copy`.
- **Runtime stage:** same pinned slim base, no uv, only the `.venv` copied
  from the builder. A dedicated non-root user with a fixed UID/GID.
  `PYTHONUNBUFFERED=1`. The app runs as an exec-form `CMD` (signals reach the
  process, so shutdown is graceful).
- **api:** `uvicorn doctrace_api.app:create_app --factory --host 0.0.0.0
  --port 8000`. Healthcheck: a Python one-liner (stdlib `urllib`, no curl in
  slim) against `/health/live`.
- **ui:** `streamlit run <installed app.py>` with the same flags as
  `make run-ui`, but listening on `0.0.0.0`. With a non-editable install,
  `app.py` lives in the venv's `site-packages`; the plan resolves that path
  at build time, never by copying sources next to the venv. Healthcheck against Streamlit's `/_stcore/health`.
- Both images set `DOCTRACE_LOG_FORMAT=json` (foundation, acceptance 3).

### Services (`compose.yaml`)

All third-party images are pinned to an exact version tag **plus digest**
(`image: qdrant/qdrant:vX.Y.Z@sha256:…`). The exact versions are chosen when
planning: latest stable, checked on the registry.

| Service | Image | Healthcheck | Volume | Depends on (condition) |
|---|---|---|---|---|
| `postgres` | `postgres:<major.minor>` | `pg_isready -h 127.0.0.1 -U app -d app` (over TCP: on first start the image's temporary init server listens only on the Unix socket, so a socket check passes too early) | `postgres_data` | — |
| `qdrant` | `qdrant/qdrant` | HTTP `/readyz` (no curl in the image; the plan picks a tool that is in it) | `qdrant_data` | — |
| `ollama` | `ollama/ollama` | `ollama list` | `ollama_models` | — |
| `ollama-init` | same image as `ollama` | — (one-shot) | — | `ollama` healthy |
| `api` | built | `/health/live` | — | `postgres`, `qdrant` healthy; `ollama-init` completed successfully |
| `ui` | built | `/_stcore/health` | — | `api` healthy |

- Long-running services use `restart: unless-stopped`; `ollama-init` uses `restart: "no"`.
- Every service has a healthcheck `start_period` sized to its cold start
  (Ollama and the first model pull take the longest).

### Model init (`ollama-init`)

A short POSIX shell script mounted into the `ollama` image, with
`OLLAMA_HOST=ollama:11434`. For each model in `DOCTRACE_LLM_MODEL` and
`DOCTRACE_EMBEDDING_MODEL`: if `ollama show <model>` succeeds, skip it;
otherwise `ollama pull <model>`. Any failure exits non-zero with a message
naming the model, so `api` never starts on a half-provisioned stack. The
skip check is what keeps later runs offline: `ollama pull` always contacts the
registry, so it runs only for missing models.

Defaults: `DOCTRACE_LLM_MODEL=qwen3.5:9b`, `DOCTRACE_EMBEDDING_MODEL=qwen3-embedding:0.6b`
(from STACK.md). The same two variables are what the API reads later, so a
model is named in exactly one place.

### GPU and CPU

- `compose.yaml`: `ollama` reserves the NVIDIA GPU (`deploy.resources.reservations.devices`,
  driver `nvidia`, `count: 1`, `capabilities: [gpu]`).
- `compose.cpu.yaml`: an override that removes that reservation with
  Compose's `!reset` tag. It contains nothing else.

### Networking and ports

- One user-defined bridge network for the whole stack. An `internal: true`
  network was rejected: Docker sets up no port mapping on internal networks
  (verified on Docker 29), so the loopback ports below would not work, and a
  forwarding proxy to work around it is more machinery than the guarantee is
  worth on a single-user laptop.
- "Offline at runtime" is therefore enforced by configuration, and each
  component's outbound call is switched off explicitly:
  - Ollama: models are pulled only by `ollama-init`, only when missing.
  - Qdrant: `QDRANT__TELEMETRY_DISABLED=true` (it reports usage by default).
  - Streamlit: `--browser.gatherUsageStats false` (already in `make run-ui`).
  - Later tasks add `HF_HUB_OFFLINE=1` when Hugging Face libraries arrive.
- Published ports are bound to `127.0.0.1` only:
  `api` 8000, `ui` 8501 (the user-facing apps); `postgres` 5432, `qdrant` 6333,
  `ollama` 11434 (local dev: `make run-api` and integration tests run on the
  host). Qdrant's gRPC port is not published (unused).

### Secrets and configuration

- **Postgres password:** a Compose secret sourced from the
  `DOCTRACE_POSTGRES_PASSWORD` variable in `.env`
  (`secrets: postgres_password: environment: DOCTRACE_POSTGRES_PASSWORD`), the
  same variable the API reads on the host, so the password lives in one place.
  The secret is mounted with `target: doctrace_postgres_password`, because
  pydantic-settings matches secret files by the full variable name, prefix
  included. `postgres` reads it via `POSTGRES_PASSWORD_FILE`; `api` reads it
  through pydantic-settings' `secrets_dir` (the field is a `SecretStr`). If
  the variable is missing, `compose up` fails. `.env.example` ships it empty,
  with a comment saying to set it.
- **`secrets_dir` only where it exists:** the settings use `/run/secrets` only
  when that directory exists (one line, commented), so host runs read `.env`
  and tests don't trip pydantic-settings' "directory does not exist" warning,
  which pytest turns into an error. Tests pass their own `_secrets_dir`.
- **Password changes:** Postgres applies `POSTGRES_PASSWORD_FILE` only when
  the volume is first created. `.env.example` says so next to the variable:
  to change it, either `ALTER USER app PASSWORD …` inside the container or
  remove the `postgres_data` volume (`docker compose down -v`, destroys data).
- **Qdrant API key:** sourced from `DOCTRACE_QDRANT_API_KEY` the same way
  (`target: doctrace_qdrant_api_key`).
  Qdrant's docs warn that without a key anyone who can
  reach the port can delete all data. Set `QDRANT__SERVICE__API_KEY` the same
  way (secret → file → env, or Qdrant's config file; the plan picks the
  mechanism Qdrant supports without putting the key in `docker inspect`). The
  API sends it as the `api-key` header. The container healthcheck uses
  `/readyz`, which doesn't need it.
- **Database user and name:** `app` / `app` (not secret, fixed in compose and
  as settings defaults).
- **New API settings** (in `doctrace_api`, subclassing `CoreSettings`; host
  defaults point at the loopback ports, compose overrides them with service names):

| Variable | Default (host) | In compose |
|---|---|---|
| `DOCTRACE_OLLAMA_URL` | `http://127.0.0.1:11434` | `http://ollama:11434` |
| `DOCTRACE_QDRANT_URL` | `http://127.0.0.1:6333` | `http://qdrant:6333` |
| `DOCTRACE_QDRANT_API_KEY` | — (required) | secret |
| `DOCTRACE_POSTGRES_HOST` | `127.0.0.1` | `postgres` |
| `DOCTRACE_POSTGRES_PORT` | `5432` | `5432` |
| `DOCTRACE_POSTGRES_DB` | `app` | `app` |
| `DOCTRACE_POSTGRES_USER` | `app` | `app` |
| `DOCTRACE_POSTGRES_PASSWORD` | — (required) | secret |
| `DOCTRACE_HEALTH_TIMEOUT_SECONDS` | `2.0` | `2.0` |
| `DOCTRACE_LLM_MODEL` | `qwen3.5:9b` | same |
| `DOCTRACE_EMBEDDING_MODEL` | `qwen3-embedding:0.6b` | same |

  The two model variables are read by `ollama-init` in this task and by the
  API's settings from task 5 on. They are added to the settings class only
  when code reads them, but documented in `.env.example` now. `.env` mirrors
  `.env.example` key for key (CLAUDE.md rule), with `DOCTRACE_POSTGRES_PASSWORD`
  and `DOCTRACE_QDRANT_API_KEY` set to locally generated values.

### API health

`GET /health` is replaced by two endpoints (Kubernetes/Compose convention:
a failing dependency must not make the container restart or be reported
unhealthy, so liveness never checks dependencies):

- `GET /health/live` → `200 {"status": "ok"}`. Today's behaviour, under its
  new path. Used by the container healthcheck.
- `GET /health/ready` → checks the three dependencies **concurrently**, each
  under `DOCTRACE_HEALTH_TIMEOUT_SECONDS`:
  - Ollama: `GET /api/version`
  - Qdrant: `GET /collections`, an authenticated endpoint, so a wrong API key
    shows as `HTTP 401` (`/readyz` skips auth and would report ok)
  - Postgres: connect and `SELECT 1`

  Response: `{"status": "ok" | "unavailable", "dependencies": {"ollama": {"status": …, "latency_ms": …, "error": …}, …}}`.
  `200` when all are ok, `503` otherwise. Errors are a short reason
  (timeout, connection refused, HTTP status), never a stack trace or a
  credential.
- Each check is a small async function behind one `DependencyCheck` Protocol
  (name + `async check()`), composed in `create_app`, so unit tests use fakes.
  Each check runs in its own child span of the request span; the readiness
  result is logged once.
- **Libraries:** `httpx` (async) for Ollama and Qdrant, the plain HTTP
  endpoints, not their SDKs (the SDKs arrive with their adapters in task 5,
  confined there by import-linter contract 6). `psycopg` 3 (async) for
  Postgres: task 3 builds its persistence on it. Exact versions via `uv add`,
  latest stable, after checking Python 3.14 wheels.

`docs/DESIGN.md`'s API list changes `GET /health (checks …)` to
`GET /health/live` · `GET /health/ready (checks Ollama, Qdrant, Postgres)`.

### Tooling

- **hadolint** lints both Dockerfiles in `make lint` and on commit, run
  through its Docker image or a pip-installable wrapper; no tool installed by
  hand beyond uv, git and Docker.
- `docker compose config --quiet` (base, and base + cpu override) runs in
  `make lint`, so a broken compose file fails the gate.
- New Makefile targets: `up` (GPU) and `up-cpu`, both
  `docker compose … up -d --build --wait` so code changes always land and the
  command returns once everything is healthy; `down` (keeps volumes); `logs`. `make check` doesn't build images (too slow for a pre-push hook; CI
  builds them in task 21).
- `CLAUDE.md` Commands section updated to the new targets.

## Tests

- **Unit** (no services): readiness aggregation with fake checks (all ok →
  200; one failing → 503 with that dependency named; one hanging → times out
  within the budget, others still reported); each real check against a stubbed
  transport (`httpx.MockTransport`) for success, HTTP error and timeout;
  `/health/live` keeps the foundation's span/log assertions; settings read the
  password from a `secrets_dir` file and never render it (`SecretStr`).
- **Integration** (`@pytest.mark.integration`, needs `make up`): `/health/ready`
  on the running stack returns 200 with all three dependencies ok.
- Coverage floor stays at 90 %.

## Acceptance

1. `make check` passes, including hadolint and `docker compose config`.
2. On a fresh machine with the NVIDIA runtime configured: `make up` pulls both
   models once, and all long-running services become `healthy`.
3. `docker compose down && docker compose up -d --no-build --wait` with the
   network disconnected brings the
   stack back to healthy: no pull is attempted (`ollama-init` logs "present,
   skipping" per model).
4. `make up-cpu` does the same on a machine without the NVIDIA runtime.
5. `curl 127.0.0.1:8000/health/ready` → 200 with three ok dependencies;
   `docker compose stop qdrant` → 503 naming `qdrant` within the timeout budget.
6. `curl 127.0.0.1:8501` serves the UI from its container.
7. `docker compose exec api id` shows a non-root user (same for `ui`);
   `docker inspect` of any service shows no password or API key.
8. Postgres, Qdrant and Ollama ports are not reachable on the host's LAN
   address, only on `127.0.0.1`.
9. `make test-integration` passes against the running stack.
10. Qdrant's telemetry is off (`QDRANT__TELEMETRY_DISABLED=true` visible in
    `docker compose config`), and the logs of every service show no outbound
    connection attempt after `ollama-init` finishes.

## Calls made by Claude

- HF downloads move to the tasks that install their libraries, not front-loaded.
- Liveness/readiness split; `/health` path replaced (nothing calls it yet).
- Compose secrets for the Postgres password and Qdrant API key; images pinned
  by tag + digest.
- One bridge network; offline enforced by switching off each outbound call
  (an `internal: true` network can't publish ports, verified on Docker 29).
- Internal service ports published on loopback for host-side dev and tests.
- `secrets_dir` active only when `/run/secrets` exists; secret files named
  after the full `DOCTRACE_` variable.
- `make up` always rebuilds (`--build --wait`); the offline check uses `--no-build`.
- Postgres healthcheck over TCP; password change documented, not automated.
- `httpx` + `psycopg` for health checks instead of vendor SDKs.
- hadolint + `docker compose config` join the gate; image builds stay out of it.
- 2 s per-dependency health timeout.

## Left to the builder

Exact image versions and digests, UID/GID values, healthcheck intervals and
retries, the Qdrant healthcheck tool and API-key mechanism (within the
constraints above), module names for the health checks, hadolint's runner,
and the Makefile recipe details.
