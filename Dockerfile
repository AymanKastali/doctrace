# syntax=docker/dockerfile:1
# The app image: Streamlit plus the RAG pipeline. `models-init` runs it too, to download models.

ARG PYTHON_IMAGE=python:3.14.10-slim-trixie@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604

FROM ${PYTHON_IMAGE} AS builder
COPY --from=ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
# Dependencies first, so editing the source does not invalidate this slow layer.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project
COPY src src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

FROM ${PYTHON_IMAGE} AS runtime
RUN groupadd --gid 10001 doctrace \
    && useradd --uid 10001 --gid doctrace --no-create-home --shell /usr/sbin/nologin doctrace \
    && mkdir -p /var/lib/doctrace/models \
    && chown -R 10001:10001 /var/lib/doctrace
# Owned by root, so the app user cannot modify its own code.
COPY --from=builder --chown=root:root /app/.venv /app/.venv
COPY --chown=root:root src/doctrace/app.py /app/app.py
# The user has no home directory; library caches go somewhere writable.
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 HOME=/tmp
USER 10001:10001
WORKDIR /app
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)"]
CMD ["streamlit", "run", "app.py", "--browser.gatherUsageStats", "false", "--server.headless", "true", "--server.address", "0.0.0.0", "--server.port", "8501"]
