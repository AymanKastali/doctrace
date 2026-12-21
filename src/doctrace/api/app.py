"""Composition root of the API: configures logging and tracing, then wires the routes."""

from contextlib import asynccontextmanager, nullcontext
from typing import TYPE_CHECKING

from fastapi import FastAPI
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

from doctrace.api.ingestion.body_limit import BodyLimitMiddleware
from doctrace.api.ingestion_runtime import open_ingestion as open_real_ingestion
from doctrace.api.persistence.database import open_database_engine
from doctrace.api.persistence.documents import DocumentRepository
from doctrace.api.readiness.wiring import open_dependency_checks
from doctrace.api.routes import documents, health
from doctrace.api.settings import ApiSettings
from doctrace.core.logging_config import configure_logging
from doctrace.core.observability import configure_observability

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Sequence
    from contextlib import AbstractAsyncContextManager

    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.trace import Tracer

    from doctrace.api.ingestion_runtime import IngestionRuntime
    from doctrace.api.readiness.probe import DependencyCheck

    type IngestionOpener = Callable[
        [ApiSettings, DocumentRepository, Tracer],
        AbstractAsyncContextManager[IngestionRuntime],
    ]

SERVICE_NAME = "doctrace-api"


def create_app(
    settings: ApiSettings | None = None,
    tracer_provider: TracerProvider | None = None,
    readiness_checks: Sequence[DependencyCheck] | None = None,
    open_ingestion: IngestionOpener = open_real_ingestion,
) -> FastAPI:
    """Build the app; tests pass their own settings, tracer provider, checks and ingestion."""
    resolved_settings = ApiSettings() if settings is None else settings
    if tracer_provider is None:
        active_tracer_provider = configure_observability(SERVICE_NAME, resolved_settings)
    else:
        configure_logging(resolved_settings.log_level, resolved_settings.log_format)
        active_tracer_provider = tracer_provider

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        # The engine connects lazily, so opening it needs no running Postgres.
        async with open_database_engine(resolved_settings, active_tracer_provider) as engine:
            checks_context = (
                open_dependency_checks(resolved_settings, engine)
                if readiness_checks is None
                else nullcontext(readiness_checks)
            )
            tracer = active_tracer_provider.get_tracer(__name__)
            ingestion_context = open_ingestion(
                resolved_settings, DocumentRepository(engine), tracer
            )
            async with checks_context as checks, ingestion_context as ingestion:
                app.state.readiness_checks = checks
                app.state.health_timeout_seconds = resolved_settings.health_timeout_seconds
                app.state.tracer = tracer
                app.state.document_service = ingestion.document_service
                app.state.ingestion_task = ingestion.worker_task
                yield

    app = FastAPI(title="doctrace", lifespan=lifespan)
    app.add_middleware(
        BodyLimitMiddleware,
        path=documents.router.prefix,
        max_upload_bytes=resolved_settings.max_upload_bytes,
    )
    app.include_router(health.router)
    app.include_router(documents.router)
    # Only the server span per request; ASGI receive/send child spans are noise.
    FastAPIInstrumentor.instrument_app(
        app, tracer_provider=active_tracer_provider, exclude_spans=["receive", "send"]
    )
    return app
