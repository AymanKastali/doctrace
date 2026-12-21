"""Composition root of the API: configures logging and tracing, then wires the routes."""

from typing import TYPE_CHECKING

from fastapi import FastAPI
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

from doctrace_api.routes import health
from doctrace_core.logging_config import configure_logging
from doctrace_core.observability import configure_observability
from doctrace_core.settings import CoreSettings

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider

SERVICE_NAME = "doctrace-api"


def create_app(
    settings: CoreSettings | None = None, tracer_provider: TracerProvider | None = None
) -> FastAPI:
    """Build the app; tests pass their own settings and an in-memory tracer provider."""
    resolved_settings = CoreSettings() if settings is None else settings
    if tracer_provider is None:
        active_tracer_provider = configure_observability(SERVICE_NAME, resolved_settings)
    else:
        configure_logging(resolved_settings.log_level, resolved_settings.log_format)
        active_tracer_provider = tracer_provider

    app = FastAPI(title="doctrace")
    app.include_router(health.router)
    # Only the server span per request; ASGI receive/send child spans are noise.
    FastAPIInstrumentor.instrument_app(
        app, tracer_provider=active_tracer_provider, exclude_spans=["receive", "send"]
    )
    return app
