"""The one place logging is configured: structlog and stdlib records share one pipeline."""

import logging
import sys
from typing import TYPE_CHECKING

import structlog
from opentelemetry import trace

if TYPE_CHECKING:
    from structlog.typing import EventDict, Processor, WrappedLogger

    from doctrace.core.settings import LogFormat, LogLevel

_UVICORN_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access")


def configure_logging(level: LogLevel, log_format: LogFormat) -> None:
    """Send structlog and stdlib records through one handler on stdout.

    Safe to call again: the root handler is replaced, never added to.
    """
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            *_shared_processors(),
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )
    _install_root_handler(level, _formatter_for(log_format))
    _route_uvicorn_to_root()


def _shared_processors() -> list[Processor]:
    """Processors run on every record, whether it came from structlog or stdlib."""
    return [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        _add_trace_context,
        structlog.processors.StackInfoRenderer(),
    ]


def _add_trace_context(
    _logger: WrappedLogger, _method_name: str, event_dict: EventDict
) -> EventDict:
    """Add the active span's `trace_id` and `span_id`, in OpenTelemetry hex format."""
    span_context = trace.get_current_span().get_span_context()
    if not span_context.is_valid:
        return event_dict
    event_dict["trace_id"] = format(span_context.trace_id, "032x")
    event_dict["span_id"] = format(span_context.span_id, "016x")
    return event_dict


def _formatter_for(log_format: LogFormat) -> structlog.stdlib.ProcessorFormatter:
    json_renderers: list[Processor] = [
        structlog.processors.dict_tracebacks,
        structlog.processors.JSONRenderer(),
    ]
    console_renderers: list[Processor] = [structlog.dev.ConsoleRenderer()]
    renderers = json_renderers if log_format == "json" else console_renderers
    return structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=_shared_processors(),
        processors=[structlog.stdlib.ProcessorFormatter.remove_processors_meta, *renderers],
    )


def _install_root_handler(level: LogLevel, formatter: logging.Formatter) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)


def _route_uvicorn_to_root() -> None:
    """Uvicorn installs its own handlers; drop them so its records reach the root handler."""
    for name in _UVICORN_LOGGERS:
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers.clear()
        uvicorn_logger.propagate = True
