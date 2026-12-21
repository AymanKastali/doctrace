"""Ingestion openers for app tests that are about something else."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from doctrace.api.ingestion_runtime import IngestionRuntime


@asynccontextmanager
async def no_ingestion(*_collaborators: object) -> AsyncGenerator[IngestionRuntime]:
    """A runtime whose worker idles and whose document service must never be called."""
    idle_worker = asyncio.create_task(asyncio.Event().wait())
    try:
        yield IngestionRuntime(document_service=None, worker_task=idle_worker)  # ty: ignore[invalid-argument-type]
    finally:
        idle_worker.cancel()
