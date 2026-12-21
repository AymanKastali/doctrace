# Task 1 — Foundation: design

Date: 2026-12-21 · Parent design: [`docs/DESIGN.md`](../../DESIGN.md) · Stack: [`docs/STACK.md`](../../STACK.md)

## Intent

Lay the ground every later task builds on: a modular repository whose
boundaries are enforced by tooling, one quality gate (`make check`) that runs
before every push, and the shared plumbing (config, logging, tracing) that
every stage will use. The finished task proves the plumbing end to end with
the smallest possible app: one API request produces one span and a JSON log
line carrying the same trace id.

## Goals

1. A uv workspace whose packages map to real dependency boundaries.
2. Architecture rules checked by import-linter as part of `make check`.
3. `doctrace_core`: settings base, structlog logging with trace correlation,
   OpenTelemetry tracing setup. Used by both apps.
4. A minimal `doctrace_api` (FastAPI, `GET /health` liveness) and
   `doctrace_ui` (Streamlit stub page), both wired to `core`.
5. Makefile as the single entry point; pre-commit hooks: fast fixers and a
   secret scan on commit, the full gate on push.
6. `.env.example` documenting every variable.

## Non-goals (this task)

- Docker images and compose (task 2). Containers get JSON logs by setting
  `DOCTRACE_LOG_FORMAT=json`; nothing container-specific is built here.
- `/health` dependency checks for Ollama, Qdrant, Postgres (task 2).
- The `engine` package and its contracts (task 4 creates them).
- OTLP export to Langfuse (task 16).
- CI (task 21).

## Anti-goals

- Empty placeholder packages or folders "for later".
- A rule documented in prose but not enforced by a tool.
- `print`, or `logging` configured anywhere other than `doctrace_core`.

## Constraints (decided by the author)

- **Python 3.14**, pinned to 3.14.10 in `.python-version`;
  `requires-python = ">=3.14,<3.15"`.
- **Latest stable version of every tool and library**, checked on PyPI at
  planning time and pinned exactly (`==`).
- **Clean, isolated, modular layout**, with **import-linter** to enforce it.

## Target architecture (all tasks)

A uv workspace. The root `pyproject.toml` is a virtual workspace root (no
package of its own) holding shared tool config and the dev dependency group.
Each member is a package with its own `pyproject.toml`, `src/` layout and
`tests/`.

```
packages/
  core/    doctrace_core    settings, logging, telemetry. No vendor or app deps.
  engine/  doctrace_engine  RAG pipeline (task 4+). No FastAPI or Streamlit installed.
    ports/       Protocols: Embedder, LLM, Reranker, VectorStore, ...
    stages/      one subpackage per stage: models.py (Pydantic I/O) + stage.py
    pipelines/   ingestion.py, chat.py: compose stages in order
    adapters/    ollama/, qdrant/, docling/, presidio/: implement ports
  api/     doctrace_api     FastAPI routes, Postgres persistence, composition root
  ui/      doctrace_ui      Streamlit; talks to the API over HTTP only
```

Boundaries are enforced twice: by dependencies (a package can't import what
it doesn't install) and by import-linter contracts in the root
`pyproject.toml`:

| # | Contract | Rule | Added in |
|---|---|---|---|
| 1 | `independence` | `doctrace_api` ⟂ `doctrace_ui` | task 1 |
| 2 | `forbidden` | `doctrace_core` imports no other doctrace package | task 1 |
| 3 | `forbidden` | `doctrace_engine` imports neither `api` nor `ui` | task 4 |
| 4 | `layers` (engine) | `pipelines \| adapters` → `stages` → `ports` | task 4 |
| 5 | `independence` | stages never import each other | task 4 |
| 6 | `protected` (`include_external_packages`) | each vendor SDK (`qdrant_client`, `ollama`, `docling`, `presidio_*`) importable only by its own adapter | as each adapter lands |
| 7 | `acyclic_siblings` | no import cycles in any package | task 1 |

A contract is added in the same task that creates the modules it names
(import-linter fails on missing modules, and empty packages are an anti-goal).

## Task 1 scope

### `doctrace_core`

- **`settings`**: a pydantic-settings base class with the shared variables
  below (env prefix `DOCTRACE_`, reads `.env` if present). Each app subclasses
  it for its own variables.
- **`logging`**: `configure_logging(settings)` — the only place logging is
  configured. structlog with a shared processor chain; stdlib `logging`
  (uvicorn, libraries) routed through the same chain. Every event inside an
  active span carries `trace_id` and `span_id` (hex, OTel format). Renderer:
  `json` → JSON lines; `console` → structlog's rich console output and
  tracebacks.
- **`telemetry`**: `configure_tracing(settings)` — a `TracerProvider` with
  resource `service.name`; exporter `console` or `none`. The console exporter
  writes one compact JSON span per line to **stderr**, so stdout stays pure
  JSON log lines in `json` mode (my call). Idempotent (safe to call twice,
  which Streamlit's reruns require).

| Variable | Default | Meaning |
|---|---|---|
| `DOCTRACE_LOG_LEVEL` | `INFO` | Minimum log level |
| `DOCTRACE_LOG_FORMAT` | `console` | `console` (local) or `json` (containers) |
| `DOCTRACE_TRACE_EXPORTER` | `console` | `console` or `none`; `otlp` arrives with Langfuse (task 16) |

`service.name` is fixed per app in code (`doctrace-api`, `doctrace-ui`), not configured.

### `doctrace_api`

- An app factory (`create_app(settings)`) that configures logging and tracing
  and instruments FastAPI with `opentelemetry-instrumentation-fastapi`.
- `GET /health` → `200 {"status": "ok"}` (liveness only), logs one event.
- Run locally with `make run-api` (uvicorn, reload).

### `doctrace_ui`

- A single Streamlit page ("doctrace", placeholder text) that configures
  logging and tracing once (cached resource) and logs a startup event.
- Run locally with `make run-ui`. No API calls yet.

### Tooling

- **ruff**: format + a broad lint rule set including `S` (bandit), configured
  once at the root. Builder picks the exact rule set; tests may relax `S101`.
- **ty**: checks all packages and tests; warnings are errors.
- **pytest**: `--strict-markers`, `integration` marker registered and
  deselected by default; `pytest-cov` with a fail-under threshold of 90 %
  (my call).
- **import-linter**: contracts 1, 2, 7.
- **pip-audit** on the locked dependencies; **gitleaks** for secrets.
- **Makefile** targets: `help` (default), `install`, `format`, `lint`,
  `typecheck`, `imports`, `test`, `test-integration`, `audit`, `secrets`,
  `check` (lint + typecheck + imports + test + audit + secrets, no fixers),
  `run-api`, `run-ui`.
- **pre-commit** (`default_install_hook_types: [pre-commit, pre-push]`):
  - on commit: ruff format, ruff check `--fix`, gitleaks, basic hygiene hooks
    (trailing whitespace, EOF, TOML/YAML validity, large files, merge
    conflicts), `uv lock --check`.
  - on push: `make check`.
  - Hook revisions pinned to exact tags. No hook needs a tool the developer
    must install by hand beyond uv and git.

### Docs touched

- `docs/STACK.md`: add Python 3.14, uv workspace layout, import-linter,
  pytest-cov, OTel FastAPI instrumentation to the tooling table, and a short
  "Code layout" section pointing to the architecture above.
- `CLAUDE.md`: commands list updated if names change (e.g. the eval entry
  point becomes a module of `doctrace_engine`, not `doctrace`).
- `docs/PROGRESS.md`: tick task 1 inside the PR, so merging it marks it done.

## Known risk

The workspace shares one lockfile under `requires-python = ">=3.14,<3.15"`.
If a later heavy dependency (Docling, torch, spaCy for Presidio,
fastembed/onnxruntime, Ragas) lacks 3.14 wheels, it blocks the whole stack.
Checked when planning task 4, not now.

## Acceptance

1. `make install && make check` passes on a fresh clone.
2. `make run-api`, then `curl localhost:8000/health` → `{"status":"ok"}`; the
   terminal shows the span and a log line whose `trace_id` matches it.
3. With `DOCTRACE_LOG_FORMAT=json`, the same request logs a JSON line with
   `trace_id` and `span_id`, and uvicorn's access log is JSON too.
4. `make run-ui` serves the stub page and logs a startup event.
5. A deliberate `doctrace_ui → doctrace_api` import makes `make imports` fail.
6. Unit tests cover: settings defaults and env override; trace id injection
   (log inside a span has the span's ids, log outside has none); JSON vs
   console rendering; `/health` returns 200 and emits exactly one server span
   whose trace id equals the logged one (in-memory exporter); the Streamlit
   page runs without exceptions (`streamlit.testing.v1.AppTest`).

## Calls made by Claude

- Four packages, not one (deployment and dependency isolation; engine free of web frameworks).
- `DOCTRACE_` env prefix; console exporter by default; `none` for quiet runs.
- 90 % coverage floor.
- `/health` is liveness only until task 2.
- Console spans go to stderr, one per line.

## Left to the builder

Exact ruff rule set, internal module names inside `core`, test file layout,
Makefile recipe details, pre-commit hook selection beyond the list above.
