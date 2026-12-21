# syntax=docker/dockerfile:1
# One image per app, each a target named like its APP build arg:
# `docker build --target api --build-arg APP=api .` (or `ui` for both).
# Build context: the repository root (see .dockerignore).

ARG PYTHON_IMAGE=python:3.14.10-slim-trixie@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604

# --- Build stages ---------------------------------------------------------------------------

FROM ${PYTHON_IMAGE} AS builder
COPY --from=ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./

# The extra named by APP: dependencies first, so source edits don't invalidate that layer; then
# the sources, installed non-editable, because the runtime stage copies only the venv.
FROM builder AS app-builder
ARG APP
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project --extra "${APP}"
# Only the package root, core, the engine and this app: an image never ships another app's code.
# The API's settings extend the engine's; the engine's own libraries come with their extra.
COPY src/doctrace/__init__.py src/doctrace/py.typed src/doctrace/
COPY src/doctrace/core src/doctrace/core
COPY src/doctrace/engine src/doctrace/engine
COPY src/doctrace/${APP} src/doctrace/${APP}
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable --extra "${APP}"

# Each target refuses a venv built for another app, so a mismatched APP fails the build.
FROM app-builder AS api-builder
ARG APP
RUN test "$APP" = api || { echo "target api needs --build-arg APP=api, got '$APP'" >&2; exit 1; }

FROM app-builder AS ui-builder
ARG APP
RUN test "$APP" = ui || { echo "target ui needs --build-arg APP=ui, got '$APP'" >&2; exit 1; }
# A stable path to the installed app script, independent of the Python version in site-packages.
RUN app_script="$(/app/.venv/bin/python -c 'import doctrace.ui, pathlib; print(pathlib.Path(doctrace.ui.__file__).with_name("app.py"))')" \
    && ln -s "$app_script" /app/.venv/doctrace_ui_app.py

# --- Runtime stages -------------------------------------------------------------------------
# Each app target copies its venv owned by root, so the app user can't modify its own code.

FROM ${PYTHON_IMAGE} AS runtime
RUN groupadd --gid 10001 doctrace \
    && useradd --uid 10001 --gid doctrace --no-create-home --shell /usr/sbin/nologin doctrace \
    && mkdir -p /var/lib/doctrace/uploads /var/lib/doctrace/models \
    && chown -R 10001:10001 /var/lib/doctrace
# Named volumes mounted on these directories inherit the app user as owner.
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 DOCTRACE_LOG_FORMAT=json
USER 10001:10001

FROM runtime AS api
COPY --from=api-builder --chown=root:root /app/.venv /app/.venv
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=3)"]
CMD ["uvicorn", "doctrace.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]

FROM runtime AS ui
COPY --from=ui-builder --chown=root:root /app/.venv /app/.venv
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)"]
CMD ["streamlit", "run", "/app/.venv/doctrace_ui_app.py", "--browser.gatherUsageStats", "false", "--server.headless", "true", "--server.address", "0.0.0.0", "--server.port", "8501"]
