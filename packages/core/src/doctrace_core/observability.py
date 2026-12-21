"""Startup wiring every app shares: logging and tracing configured from the core settings."""

from typing import TYPE_CHECKING

from doctrace_core.logging_config import configure_logging
from doctrace_core.tracing import configure_tracing

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider

    from doctrace_core.settings import CoreSettings


def configure_observability(service_name: str, settings: CoreSettings) -> TracerProvider:
    """Configure logging, then build and register the global tracer provider."""
    configure_logging(settings.log_level, settings.log_format)
    return configure_tracing(service_name, settings.trace_exporter)
