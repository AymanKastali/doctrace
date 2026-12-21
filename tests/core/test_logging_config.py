import json
import logging

import pytest
import structlog
from opentelemetry.sdk.trace import TracerProvider

from doctrace.core.logging_config import configure_logging


def _json_lines(output: str) -> list[dict]:
    return [json.loads(line) for line in output.splitlines()]


def test_json_line_inside_span_carries_span_ids(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", "json")
    tracer = TracerProvider().get_tracer("test")
    with tracer.start_as_current_span("s") as span:
        structlog.get_logger("t").info("hello")
    [record] = _json_lines(capsys.readouterr().out)
    context = span.get_span_context()
    assert record["event"] == "hello"
    assert record["trace_id"] == format(context.trace_id, "032x")
    assert record["span_id"] == format(context.span_id, "016x")


def test_json_line_outside_span_has_no_trace_ids(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", "json")
    structlog.get_logger("t").info("hello")
    [record] = _json_lines(capsys.readouterr().out)
    assert "trace_id" not in record
    assert "span_id" not in record


def test_stdlib_records_render_as_json(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", "json")
    logging.getLogger("uvicorn.error").warning("x")
    [record] = _json_lines(capsys.readouterr().out)
    assert record["event"] == "x"
    assert record["level"] == "warning"
    assert "timestamp" in record


def test_exception_is_one_json_line(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", "json")
    try:
        raise ValueError  # noqa: TRY301 - the test needs a live exception
    except ValueError:
        structlog.get_logger("t").exception("boom")
    [record] = _json_lines(capsys.readouterr().out)
    assert "ValueError" in json.dumps(record["exception"])


def test_stdlib_exception_is_one_json_line(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", "json")
    try:
        raise ValueError  # noqa: TRY301 - the test needs a live exception
    except ValueError:
        logging.getLogger("library").exception("boom")
    [record] = _json_lines(capsys.readouterr().out)
    assert "ValueError" in json.dumps(record["exception"])


def test_console_format_is_not_json(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", "console")
    structlog.get_logger("t").info("hello")
    output = capsys.readouterr().out
    assert "hello" in output
    with pytest.raises(json.JSONDecodeError):
        json.loads(output)


def test_configuring_twice_does_not_duplicate_lines(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", "json")
    configure_logging("INFO", "json")
    structlog.get_logger("t").info("once")
    assert len(capsys.readouterr().out.splitlines()) == 1


def test_reconfiguring_switches_format(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", "console")
    configure_logging("INFO", "json")
    structlog.get_logger("t").info("hello")
    [record] = _json_lines(capsys.readouterr().out)
    assert record["event"] == "hello"


def test_level_filters_lower_records(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("WARNING", "json")
    structlog.get_logger("t").info("quiet")
    logging.getLogger("library").info("quiet")
    assert capsys.readouterr().out == ""
