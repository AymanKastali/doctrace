# Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Project overrides (CLAUDE.md wins over the skills):** make **no commits** while developing — there are no per-task commit steps. Load the `clean-code` skill before writing production code (`src/`). No per-task review: when all tasks are done, run `/clean-code:review <changed files> --fix` until the verdict is `approve`, then `make check`, then present for the author's review. Commits, push and PR happen only after approval (see "After approval").

**Goal:** A uv workspace (`core`, `api`, `ui`) with config, logging and tracing plumbing in `core`, a traced `/health` endpoint, a stub Streamlit page, import-linter contracts, and one `make check` gate run by a pre-push hook.

**Architecture:** Virtual workspace root holds all tool config and the dev dependency group; each package has its own `pyproject.toml`, `src/` layout and `tests/`. `doctrace_core` is the only place logging and tracing are configured; apps call it at startup. Boundaries are enforced by dependencies (what each package installs) and by import-linter.

**Tech Stack (exact pins, verified on PyPI 2026-12-21):** Python 3.14.10 · uv 0.14.0 / uv_build 0.14.0 · fastapi 0.168.3 · uvicorn 0.58.0 · streamlit 1.68.0 · pydantic 2.14.4 · pydantic-settings 2.16.4 · structlog 26.1.0 · rich 15.0.0 · opentelemetry-api / -sdk 1.46.2 · opentelemetry-instrumentation-fastapi 0.67b2 · httpx 0.29.0 · dev: ruff 0.17.8 · ty 1.5.0 · pytest 9.2.0 · pytest-cov 7.1.0 · import-linter 2.18 · pip-audit 2.10.1 · pre-commit 4.7.0 · hooks: pre-commit-hooks v6.0.0 · ruff-pre-commit v0.17.8 · gitleaks v8.30.1.

**Spec:** [`docs/superpowers/specs/2026-12-21-foundation-design.md`](../specs/2026-12-21-foundation-design.md)

## Global Constraints

- `requires-python = ">=3.14,<3.15"`; `.python-version` = `3.14.10`.
- Every dependency pinned exactly (`==`), added with `uv add` (never hand-edit `uv.lock`). Root `[tool.uv] required-version = "==0.14.0"` (run `uv self update` first).
- Env prefix `DOCTRACE_`; variables: `DOCTRACE_LOG_LEVEL` (default `INFO`), `DOCTRACE_LOG_FORMAT` (`console`|`json`, default `console`), `DOCTRACE_TRACE_EXPORTER` (`console`|`none`, default `console`).
- `service.name` fixed in code: `doctrace-api`, `doctrace-ui`.
- Console span exporter → **stderr**, one compact JSON span per line. Logs → stdout.
- No `print`; logging configured only in `doctrace_core`; `structlog.get_logger(__name__)` everywhere else.
- No empty placeholder packages; no `engine` package in this task.
- Runtime is offline: nothing may call the internet at runtime (incl. Streamlit usage stats).
- Tests: no `__init__.py` in `tests/` dirs; `--import-mode=importlib`; `integration` marker registered and deselected by default.

## Review Focus

1. Invalid env value (e.g. `DOCTRACE_LOG_FORMAT=xml`) → startup fails with a validation error naming the field, not a silent default. Test in Task 1.
2. Configuring twice (Streamlit reruns, uvicorn reload, test suites) → no duplicated log lines, no OTel "Overriding of current TracerProvider" warning. Tests in Tasks 2 and 3.
3. An exception logged in `json` mode → exactly one JSON line with the traceback inside it, never multi-line output. Test in Task 2.
4. A stdlib `logging` record (uvicorn, libraries) in `json` mode → JSON with `level`, `timestamp` and, inside a span, `trace_id`. Test in Task 2.
5. Streamlit's usage-stats call breaks the offline rule → `make run-ui` disables it. Verification in Task 5.

---

### Task 1: Workspace, tooling, and core settings

**Files:**
- Create: `pyproject.toml` (virtual root: `[tool.uv.workspace] members = ["packages/*"]`, `[dependency-groups] dev`, `[tool.uv] required-version`, ruff / ty / pytest / coverage config)
- Create: `.python-version`
- Create: `packages/core/pyproject.toml` (`name = "doctrace-core"`, build backend `uv_build==0.14.0`, deps: pydantic, pydantic-settings)
- Create: `packages/core/src/doctrace_core/__init__.py` (empty), `py.typed`
- Create: `packages/core/src/doctrace_core/settings.py`
- Create: `.env.example`
- Create: `Makefile` (targets this task: `help`, `install`, `format`, `lint`, `typecheck`, `test`, `test-integration`)
- Modify: `.gitignore` (add `.coverage`, `htmlcov/`, `dist/`)
- Test: `packages/core/tests/test_settings.py`

**Interfaces:**
- Produces:
  - `LogFormat = Literal["console", "json"]`, `TraceExporter = Literal["console", "none"]`, `LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]`
  - `class CoreSettings(BaseSettings)`: `log_level: LogLevel = "INFO"`, `log_format: LogFormat = "console"`, `trace_exporter: TraceExporter = "console"`; `model_config = SettingsConfigDict(env_prefix="DOCTRACE_", env_file=".env", extra="ignore", frozen=True)`. Apps use it directly until they get their own variables (task 2+ subclasses it).

Config decisions:
- ruff: `target-version = "py314"`, `line-length = 100`, `select = ["ALL"]` with a short, commented `ignore` list for rules that conflict with the formatter (`COM812`, `ISC001`) and docstring rules not wanted on every function (`D1`); `[tool.ruff.lint.pydocstyle] convention = "google"`; per-file ignores for `**/tests/**`: `S101`, `PLR2004`, `D`.
- ty: `[tool.ty.src] include = ["packages"]`; `error-on-warning` stays at its default `true`.
- pytest: `testpaths = ["packages"]`, `addopts = "--strict-markers --strict-config --import-mode=importlib -m 'not integration'"`, `markers = ["integration: needs docker compose services"]`, `filterwarnings = ["error"]`.
- coverage: `[tool.coverage.run] source_pkgs = ["doctrace_core", "doctrace_api", "doctrace_ui"]`, `branch = true`; `[tool.coverage.report] fail_under = 90`, `show_missing = true`. `make test` runs `uv run pytest --cov`; running a single test file stays coverage-free.
- Makefile: `.DEFAULT_GOAL := help`; `help` prints targets from `## ` comments; `install` = `uv sync --locked --all-packages` (+ hooks, added in Task 7); `test-integration` = `uv run pytest -m integration`.

- [ ] **Step 1: Bootstrap the workspace.** `uv self update`, create root + core `pyproject.toml`, `uv add --package doctrace-core pydantic==2.14.4 pydantic-settings==2.16.4`, `uv add --dev ruff==0.17.8 ty==1.5.0 pytest==9.2.0 pytest-cov==7.1.0`. Run `uv sync --all-packages` → succeeds, `uv.lock` created.

- [ ] **Step 2: Write the failing tests** in `packages/core/tests/test_settings.py`:

```python
def test_defaults(monkeypatch):  # clear any DOCTRACE_* in env first
    settings = CoreSettings(_env_file=None)
    assert (settings.log_level, settings.log_format, settings.trace_exporter) == ("INFO", "console", "console")

def test_env_overrides(monkeypatch):
    monkeypatch.setenv("DOCTRACE_LOG_FORMAT", "json")
    monkeypatch.setenv("DOCTRACE_TRACE_EXPORTER", "none")
    settings = CoreSettings(_env_file=None)
    assert (settings.log_format, settings.trace_exporter) == ("json", "none")

def test_invalid_value_names_the_field(monkeypatch):
    monkeypatch.setenv("DOCTRACE_LOG_FORMAT", "xml")
    with pytest.raises(ValidationError, match="log_format"):
        CoreSettings(_env_file=None)
```

- [ ] **Step 3: Run** `uv run pytest packages/core/tests/test_settings.py -v` → FAIL (import error).
- [ ] **Step 4: Implement** `CoreSettings` and the type aliases in `settings.py`.
- [ ] **Step 5: Run** the tests → PASS. Then `make lint typecheck` → clean.
- [ ] **Step 6: Write `.env.example`**: each of the three variables with a one-line comment, its allowed values and default.

---

### Task 2: Core logging with trace correlation

**Files:**
- Create: `packages/core/src/doctrace_core/logging.py`
- Test: `packages/core/tests/test_logging.py`
- Deps: `uv add --package doctrace-core structlog==26.1.0 rich==15.0.0 opentelemetry-api==1.46.2 opentelemetry-sdk==1.46.2` (the SDK is used by Task 3 and by these tests)

**Interfaces:**
- Consumes: `LogLevel`, `LogFormat` from Task 1.
- Produces:
  - `configure_logging(level: LogLevel, log_format: LogFormat) -> None` — idempotent; replaces root handlers with a single `StreamHandler(sys.stdout)` using `structlog.stdlib.ProcessorFormatter`; routes `uvicorn`, `uvicorn.error`, `uvicorn.access` to root (clear their handlers, `propagate = True`).
  - `add_trace_context(logger, method_name, event_dict) -> EventDict` — a structlog processor adding `trace_id` (`format(id, "032x")`) and `span_id` (`"016x"`) when `opentelemetry.trace.get_current_span().get_span_context().is_valid`.

Shared processor chain (used for structlog and as `foreign_pre_chain`): `merge_contextvars`, `add_log_level`, `add_logger_name`, `TimeStamper(fmt="iso", utc=True)`, `add_trace_context`, `StackInfoRenderer`. Renderer: `json` → `dict_tracebacks` + `JSONRenderer()`; `console` → `ConsoleRenderer()` (rich tracebacks). `remove_processors_meta` before the renderer. Remember `cache_logger_on_first_use` must not stop a second `configure_logging` call from taking effect (call `structlog.reset_defaults()` first, or leave caching off — builder's choice, the idempotency test decides).

- [ ] **Step 1: Write the failing tests** (each test calls `configure_logging(...)` itself, after `capsys` is active; parse stdout lines with `json.loads`):

```python
def test_json_line_inside_span_carries_span_ids(capsys):
    configure_logging("INFO", "json")
    tracer = TracerProvider().get_tracer("test")
    with tracer.start_as_current_span("s") as span:
        structlog.get_logger("t").info("hello")
    record = json.loads(capsys.readouterr().out.strip())
    ctx = span.get_span_context()
    assert record["event"] == "hello"
    assert record["trace_id"] == format(ctx.trace_id, "032x")
    assert record["span_id"] == format(ctx.span_id, "016x")

def test_json_line_outside_span_has_no_trace_ids(capsys): ...
    # assert "trace_id" not in record and "span_id" not in record

def test_stdlib_records_render_as_json(capsys):
    # logging.getLogger("uvicorn.error").warning("x") → record["level"] == "warning", "timestamp" in record

def test_exception_is_one_json_line(capsys):
    # log.exception("boom") inside `except ValueError` → stdout has exactly 1 line; record["exception"] mentions "ValueError"

def test_console_format_is_not_json(capsys):
    # configure_logging("INFO", "console"); info("hello") → "hello" in out; json.loads(out) raises JSONDecodeError

def test_configuring_twice_does_not_duplicate_lines(capsys):
    # configure twice with "json", log once → exactly 1 line

def test_level_filters_lower_records(capsys):
    # configure_logging("WARNING", "json"); info("quiet") → out == ""
```

- [ ] **Step 2: Run** `uv run pytest packages/core/tests/test_logging.py -v` → FAIL (import error).
- [ ] **Step 3: Implement** `configure_logging` and `add_trace_context`.
- [ ] **Step 4: Run** the tests → PASS; `make lint typecheck` → clean.

---

### Task 3: Core tracing

**Files:**
- Create: `packages/core/src/doctrace_core/tracing.py`
- Test: `packages/core/tests/test_tracing.py`

**Interfaces:**
- Consumes: `TraceExporter` from Task 1.
- Produces:
  - `configure_tracing(service_name: str, exporter: TraceExporter) -> TracerProvider` — builds a provider with `Resource.create({"service.name": service_name})`; `console` adds `SimpleSpanProcessor(ConsoleSpanExporter(out=sys.stderr, formatter=_one_line))` where `_one_line(span) = span.to_json(indent=None) + "\n"`; `none` adds no processor. Sets it as the global provider **once**: wrapped in `functools.cache`, so a second call with the same arguments returns the same provider and never calls `trace.set_tracer_provider` again.

- [ ] **Step 1: Write the failing tests:**

```python
def test_console_exporter_writes_one_line_per_span_to_stderr(capsys):
    provider = _build_provider("doctrace-test", "console")   # see note below
    with provider.get_tracer("t").start_as_current_span("a"): pass
    with provider.get_tracer("t").start_as_current_span("b"): pass
    captured = capsys.readouterr()
    lines = captured.err.strip().splitlines()
    assert [json.loads(l)["name"] for l in lines] == ["a", "b"]
    assert captured.out == ""

def test_resource_carries_service_name():
    provider = _build_provider("doctrace-test", "none")
    assert provider.resource.attributes["service.name"] == "doctrace-test"

def test_none_exporter_writes_nothing(capsys): ...

def test_configure_tracing_twice_returns_same_provider_without_warning(caplog):
    first = configure_tracing("doctrace-test", "none")
    second = configure_tracing("doctrace-test", "none")
    assert first is second
    assert "Overriding" not in caplog.text
```

Note: split the module into a pure `_build_provider(service_name, exporter) -> TracerProvider` (testable without touching globals) and the cached `configure_tracing` that builds + registers it. `ConsoleSpanExporter` resolves `sys.stderr` when constructed, so build the provider *after* `capsys` is active (inside the test).

- [ ] **Step 2: Run** `uv run pytest packages/core/tests/test_tracing.py -v` → FAIL.
- [ ] **Step 3: Implement** `tracing.py`.
- [ ] **Step 4: Run** → PASS; `make lint typecheck` → clean.

---

### Task 4: API package with traced `/health`

**Files:**
- Create: `packages/api/pyproject.toml` (`name = "doctrace-api"`; deps: `doctrace-core` (`[tool.uv.sources] doctrace-core = { workspace = true }`), fastapi, uvicorn, opentelemetry-instrumentation-fastapi; `uv add --dev httpx==0.29.0` in the root dev group for `TestClient`)
- Create: `packages/api/src/doctrace_api/__init__.py` (empty), `py.typed`, `app.py`, `routes/__init__.py`, `routes/health.py`
- Modify: `Makefile` (add `run-api`)
- Test: `packages/api/tests/test_health.py`

**Interfaces:**
- Consumes: `CoreSettings`, `configure_logging`, `configure_tracing`.
- Produces:
  - `create_app(settings: CoreSettings | None = None, tracer_provider: TracerProvider | None = None) -> FastAPI` in `app.py` — reads `CoreSettings()` when not given; configures logging; uses `tracer_provider` or `configure_tracing("doctrace-api", settings.trace_exporter)`; includes the health router; `FastAPIInstrumentor.instrument_app(app, tracer_provider=..., exclude_spans=["receive", "send"])`.
  - `routes/health.py`: `router = APIRouter()`; `GET /health` → `HealthResponse(status="ok")` where `class HealthResponse(BaseModel): status: Literal["ok"]`; logs `health_checked` once.
  - `make run-api`: `uv run uvicorn doctrace_api.app:create_app --factory --reload --host 127.0.0.1 --port 8000`.

- [ ] **Step 1: Write the failing tests:**

```python
def test_health_returns_ok():
    client = TestClient(create_app(CoreSettings(_env_file=None), TracerProvider()))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_health_emits_one_server_span_matching_the_log(capsys):
    exporter = InMemorySpanExporter()
    provider = TracerProvider(); provider.add_span_processor(SimpleSpanProcessor(exporter))
    settings = CoreSettings(_env_file=None, log_format="json")
    TestClient(create_app(settings, provider)).get("/health")
    server_spans = [s for s in exporter.get_finished_spans() if s.kind is SpanKind.SERVER]
    assert len(server_spans) == 1
    logged = [json.loads(l) for l in capsys.readouterr().out.splitlines()]
    health = next(r for r in logged if r["event"] == "health_checked")
    assert health["trace_id"] == format(server_spans[0].context.trace_id, "032x")
```

- [ ] **Step 2: Run** `uv run pytest packages/api -v` → FAIL.
- [ ] **Step 3: Implement** `app.py` and `routes/health.py`.
- [ ] **Step 4: Run** → PASS; `make lint typecheck` → clean.
- [ ] **Step 5: Manual check (spec acceptance 2–3):** `make run-api`; `curl -s localhost:8000/health` → `{"status":"ok"}`; terminal shows a console log line with `trace_id` and a one-line span on stderr with the same trace id. Repeat with `DOCTRACE_LOG_FORMAT=json make run-api`: stdout lines all parse as JSON (`... 2>/dev/null | python -m json.tool --json-lines`), uvicorn's access line included.

---

### Task 5: UI package with stub page

**Files:**
- Create: `packages/ui/pyproject.toml` (`name = "doctrace-ui"`; deps: `doctrace-core` (workspace), streamlit)
- Create: `packages/ui/src/doctrace_ui/__init__.py` (empty), `py.typed`, `app.py`
- Modify: `Makefile` (add `run-ui`)
- Test: `packages/ui/tests/test_app.py`

**Interfaces:**
- Consumes: `CoreSettings`, `configure_logging`, `configure_tracing`.
- Produces:
  - `app.py`: a `@st.cache_resource` function `_init_observability() -> None` that loads `CoreSettings()`, calls `configure_logging` and `configure_tracing("doctrace-ui", ...)`, and logs `ui_started`; then `st.title("doctrace")` and one placeholder line (`st.caption("Upload and chat arrive in later tasks.")`).
  - `make run-ui`: `uv run streamlit run packages/ui/src/doctrace_ui/app.py --browser.gatherUsageStats false --server.address 127.0.0.1`.

- [ ] **Step 1: Write the failing test:**

```python
APP = Path(__file__).parents[1] / "src" / "doctrace_ui" / "app.py"

def test_page_renders_without_exceptions(monkeypatch):
    monkeypatch.setenv("DOCTRACE_TRACE_EXPORTER", "none")
    at = AppTest.from_file(str(APP)).run()
    assert not at.exception
    assert at.title[0].value == "doctrace"
```

- [ ] **Step 2: Run** `uv run pytest packages/ui -v` → FAIL.
- [ ] **Step 3: Implement** `app.py`.
- [ ] **Step 4: Run** → PASS; `make lint typecheck` → clean.
- [ ] **Step 5: Manual check (acceptance 4, review focus 5):** `make run-ui` → page at `127.0.0.1:8501` shows "doctrace"; `ui_started` logged once even after reloading the page twice; the startup banner does not mention usage-stats collection.

---

### Task 6: Architecture contracts

**Files:**
- Modify: root `pyproject.toml` (`[tool.importlinter]`), `Makefile` (add `imports`)
- Deps: `uv add --dev import-linter==2.18`

**Interfaces:**
- Produces: `make imports` = `uv run lint-imports`.

Config (`root_packages = ["doctrace_core", "doctrace_api", "doctrace_ui"]`):
1. `independence`: `modules = ["doctrace_api", "doctrace_ui"]` — "Apps never import each other".
2. `forbidden`: `source_modules = ["doctrace_core"]`, `forbidden_modules = ["doctrace_api", "doctrace_ui"]` — "Core imports no app".
3. `acyclic_siblings`: `ancestors = ["doctrace_core", "doctrace_api", "doctrace_ui"]` — "No import cycles".
Each contract gets a `broken_contract_guidance` line telling the reader where the code belongs instead.

- [ ] **Step 1: Add the contracts**; run `make imports` → 3 kept, 0 broken.
- [ ] **Step 2: Prove they bite (acceptance 5):** temporarily add `import doctrace_api` to `packages/ui/src/doctrace_ui/app.py`; `make imports` → contract 1 BROKEN, exit code ≠ 0. Remove the line; `make imports` → passes.

---

### Task 7: Security scans, the gate, and git hooks

**Files:**
- Create: `.pre-commit-config.yaml`
- Modify: `Makefile` (add `audit`, `secrets`, `check`; `install` also runs `uv run pre-commit install`)
- Deps: `uv add --dev pip-audit==2.10.1 pre-commit==4.7.0`

**Interfaces:**
- Produces:
  - `make audit`: `uv export --frozen --all-packages --all-groups --no-emit-workspace --format requirements.txt -o "$$tmp"` into a `mktemp` file, then `uv run pip-audit --strict --disable-pip --require-hashes -r "$$tmp"`.
  - `make secrets`: `uv run pre-commit run gitleaks --all-files` (pre-commit provisions gitleaks; no manual install).
  - `make check`: `lint typecheck imports test audit secrets`, in that order, no fixers (`lint` = `ruff format --check` + `ruff check`).
  - `.pre-commit-config.yaml`: `default_install_hook_types: [pre-commit, pre-push]`, `default_stages: [pre-commit]`; repos pinned to exact tags: `pre-commit-hooks v6.0.0` (`trailing-whitespace`, `end-of-file-fixer`, `check-toml`, `check-yaml`, `check-added-large-files`, `check-merge-conflict`), `ruff-pre-commit v0.17.8` (`ruff-check --fix`, `ruff-format`), `gitleaks v8.30.1` (`gitleaks`), and local hooks: `uv-lock-check` (`uv lock --check`, `language: system`, `files: (pyproject\.toml|uv\.lock)$`) and `make-check` (`entry: make check`, `language: system`, `pass_filenames: false`, `always_run: true`, `stages: [pre-push]`).

- [ ] **Step 1: Write the config and Makefile targets.**
- [ ] **Step 2: Run** `make install` → hooks installed for both `pre-commit` and `pre-push`.
- [ ] **Step 3: Run** `uv run pre-commit run --all-files` → all pass (fixers may modify files once; rerun → all pass). Confirm gitleaks ran without a manual Go/gitleaks install (pre-commit bootstraps Go for `language: golang` hooks); if it can't, switch to the gitleaks `docker` hook id and note it in STACK.md.
- [ ] **Step 4: Prove the gate bites:** temporarily add `AWS_SECRET_ACCESS_KEY = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"` to a scratch file under `packages/` → `make secrets` fails; delete it. Then `make check` → all green, coverage ≥ 90 %.

---

### Task 8: Docs and acceptance

**Files:**
- Modify: `docs/STACK.md` (tooling table: Python 3.14, uv workspace, import-linter, pytest-cov, OTel FastAPI instrumentation; new short "Code layout" section linking to the spec's target architecture)
- Modify: `CLAUDE.md` (Commands: add `make run-api`, `make run-ui`, `make imports`; eval command becomes `python -m doctrace_engine.eval` — the engine package lands in task 4)
- Modify: `docs/PROGRESS.md` (tick task 1)

- [ ] **Step 1: Update the three docs.**
- [ ] **Step 2: Acceptance run from a fresh clone of the working tree:** `git clone` is impossible before the first commit, so instead: `rm -rf .venv && make install && make check` → passes. Re-run the manual checks of Task 4 Step 5 and Task 5 Step 5.
- [ ] **Step 3: Review:** `/clean-code:review <all changed files> --fix` until `approve`; `make check` again → green.
- [ ] **Step 4: Present to the author** for local review. Stop and wait for approval.

---

## After approval

Precondition: `main` has a first commit, pushed to `origin`, containing `CLAUDE.md`, `.gitignore`, `docs/DESIGN.md`, `docs/STACK.md`, `docs/PROGRESS.md`. The work sits on a fresh branch `task/01-foundation` from it.

Logical commits (each passes the commit hooks; the push runs `make check`):
1. `build: set up uv workspace and tooling` — root `pyproject.toml`, `.python-version`, `uv.lock`, `Makefile`, `.gitignore`
2. `feat(core): add settings, logging and tracing` — `packages/core/`, `.env.example`
3. `feat(api): add traced health endpoint` — `packages/api/`
4. `feat(ui): add stub Streamlit page` — `packages/ui/`
5. `build: enforce architecture contracts and pre-push gate` — import-linter config, `.pre-commit-config.yaml`
6. `docs: add foundation spec and plan, update stack and progress` — `docs/`, `CLAUDE.md`

Trade-off: development makes no commits, so `uv.lock` and the `Makefile` exist only in their final form. Commit 1 carries them, which means commits 1–4 are not each buildable on their own; the PR head is. Each commit still passes the commit hooks, because the hooks see the full working tree.

Push, open a non-draft PR, report the link. Never merge until told.

After the author merges it: `git switch main && git pull`, then delete `task/01-foundation` locally (`git branch -d`) and on the remote (`git push origin --delete`). Only `main` remains.
