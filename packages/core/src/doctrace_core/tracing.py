"""The one place the OpenTelemetry tracer provider is built and registered."""

import functools
import sys
from typing import TYPE_CHECKING

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import ReadableSpan

    from doctrace_core.settings import TraceExporter


@functools.cache
def configure_tracing(service_name: str, exporter: TraceExporter) -> TracerProvider:
    """Build the provider and register it globally; repeat calls return the same provider.

    Raises:
        RuntimeError: this process already has a tracer provider, registered elsewhere
            or by a call with other arguments.
            OpenTelemetry never replaces a registered provider.
    """
    if _sdk_provider_is_registered():
        msg = (
            f"Cannot register a tracer provider for ({service_name!r}, {exporter!r}): "
            "this process already has one; configure tracing once per process."
        )
        raise RuntimeError(msg)
    provider = _build_provider(service_name, exporter)
    trace.set_tracer_provider(provider)
    return provider


def _sdk_provider_is_registered() -> bool:
    return isinstance(trace.get_tracer_provider(), TracerProvider)


def _build_provider(service_name: str, exporter: TraceExporter) -> TracerProvider:
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if exporter == "console":
        # stderr, so stdout stays pure JSON log lines in json mode.
        console_exporter = ConsoleSpanExporter(out=sys.stderr, formatter=_span_as_json_line)
        provider.add_span_processor(SimpleSpanProcessor(console_exporter))
    return provider


def _span_as_json_line(span: ReadableSpan) -> str:
    return span.to_json(indent=None) + "\n"
