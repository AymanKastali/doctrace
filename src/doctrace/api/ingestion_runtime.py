"""Assembles ingestion from the settings: upload store, engine, worker and document service."""

import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING

from doctrace.api.documents.service import DocumentService
from doctrace.api.ingestion.pipeline import IngestionPipeline, build_stages
from doctrace.api.ingestion.uploads import UploadStore
from doctrace.api.ingestion.worker import IngestionWorker
from doctrace.engine.adapters.ollama.embedder import open_ollama_embedder
from doctrace.engine.adapters.qdrant.index import open_qdrant_index

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from opentelemetry.trace import Tracer

    from doctrace.api.persistence.documents import DocumentRepository
    from doctrace.api.settings import ApiSettings


@dataclass(frozen=True)
class IngestionRuntime:
    """What the app serves documents with, and the worker task liveness watches."""

    document_service: DocumentService
    worker_task: asyncio.Task[None]


@asynccontextmanager
async def open_ingestion(
    settings: ApiSettings, repository: DocumentRepository, tracer: Tracer
) -> AsyncGenerator[IngestionRuntime]:
    """Start the worker and yield the runtime; on exit, stop the worker and close the clients."""
    uploads = UploadStore(settings.upload_dir, settings.max_upload_bytes)
    with open_qdrant_index(settings) as vector_index, open_ollama_embedder(settings) as embedder:
        pipeline = IngestionPipeline(lambda: build_stages(settings, vector_index, embedder, tracer))
        worker = IngestionWorker(
            queue=repository,
            run_pipeline=pipeline.run,
            uploads=uploads,
            vector_index=vector_index,
            tracer=tracer,
        )
        document_service = DocumentService(repository, uploads, vector_index, worker.wake)
        worker_task = asyncio.create_task(worker.run(), name="ingestion-worker")
        try:
            yield IngestionRuntime(document_service=document_service, worker_task=worker_task)
        finally:
            worker_task.cancel()
            with suppress(asyncio.CancelledError):
                await worker_task
