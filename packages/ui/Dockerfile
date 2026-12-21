# syntax=docker/dockerfile:1
# Build context: the repository root (see .dockerignore).

ARG PYTHON_IMAGE=python:3.14.10-slim-trixie@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604

FROM ${PYTHON_IMAGE} AS builder
COPY --from=ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
WORKDIR /app

# Dependencies first, so source edits don't invalidate this layer; the workspace lock needs every member.
COPY pyproject.toml uv.lock .python-version ./
COPY packages/core/pyproject.toml packages/core/
COPY packages/api/pyproject.toml packages/api/
COPY packages/ui/pyproject.toml packages/ui/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-workspace --package doctrace-ui

# Non-editable: the runtime stage copies only the venv, not the sources.
COPY packages/core/src packages/core/src
COPY packages/ui/src packages/ui/src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable --package doctrace-ui
# A stable path to the installed app script, independent of the Python version in site-packages.
RUN ln -s "$(/app/.venv/bin/python -c 'import doctrace_ui, pathlib; print(pathlib.Path(doctrace_ui.__file__).with_name("app.py"))')" /app/.venv/doctrace_ui_app.py

FROM ${PYTHON_IMAGE}
RUN groupadd --gid 10001 doctrace \
    && useradd --uid 10001 --gid doctrace --no-create-home --shell /usr/sbin/nologin doctrace
# Owned by root, so the app user can't modify its own code.
COPY --from=builder --chown=root:root /app/.venv /app/.venv
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 DOCTRACE_LOG_FORMAT=json
USER 10001:10001
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)"]
CMD ["streamlit", "run", "/app/.venv/doctrace_ui_app.py", "--browser.gatherUsageStats", "false", "--server.headless", "true", "--server.address", "0.0.0.0", "--server.port", "8501"]
