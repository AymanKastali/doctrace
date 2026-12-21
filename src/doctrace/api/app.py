"""Composition root of the API: configures logging and tracing, then wires the routes."""

from contextlib import asynccontextmanager, nullcontext
from typing import TYPE_CHECKING

from fastapi import FastAPI
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

from doctrace.api.persistence.database import open_database_engine
from doctrace.api.readiness.wiring import open_dependency_checks
from doctrace.api.routes import health
from doctrace.api.settings import ApiSettings
from doctrace.core.logging_config import configure_logging
from doctrace.core.observability import configure_observability

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

    from opentelemetry.sdk.trace import TracerProvider

    from doctrace.api.readiness.probe import DependencyCheck

SERVICE_NAME = "doctrace-api"


def create_app(
    settings: ApiSettings | None = None,
    tracer_provider: TracerProvider | None = None,
    readiness_checks: Sequence[DependencyCheck] | None = None,
) -> FastAPI:
    """Build the app; tests pass their own settings, tracer provider and readiness checks."""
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
            async with checks_context as checks:
                app.state.readiness_checks = checks
                app.state.health_timeout_seconds = resolved_settings.health_timeout_seconds
                app.state.tracer = active_tracer_provider.get_tracer(__name__)
                yield

    app = FastAPI(title="doctrace", lifespan=lifespan)
    app.include_router(health.router)
    # Only the server span per request; ASGI receive/send child spans are noise.
    FastAPIInstrumentor.instrument_app(
        app, tracer_provider=active_tracer_provider, exclude_spans=["receive", "send"]
    )
    return app
