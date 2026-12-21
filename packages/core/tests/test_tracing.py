import json

import pytest

from doctrace_core.tracing import _build_provider, configure_tracing


def test_console_exporter_writes_one_line_per_span_to_stderr(
    capsys: pytest.CaptureFixture[str],
) -> None:
    provider = _build_provider("doctrace-test", "console")
    tracer = provider.get_tracer("t")
    with tracer.start_as_current_span("a"):
        pass
    with tracer.start_as_current_span("b"):
        pass
    captured = capsys.readouterr()
    assert [json.loads(line)["name"] for line in captured.err.splitlines()] == ["a", "b"]
    assert captured.out == ""


def test_resource_carries_service_name() -> None:
    provider = _build_provider("doctrace-test", "none")
    assert provider.resource.attributes["service.name"] == "doctrace-test"


def test_none_exporter_writes_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    provider = _build_provider("doctrace-test", "none")
    with provider.get_tracer("t").start_as_current_span("a"):
        pass
    assert capsys.readouterr() == ("", "")


def test_configure_tracing_twice_returns_same_provider_without_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    first = configure_tracing("doctrace-test", "none")
    second = configure_tracing("doctrace-test", "none")
    assert first is second
    assert "Overriding" not in caplog.text


def test_configure_tracing_with_other_arguments_raises() -> None:
    configure_tracing("doctrace-test", "none")
    with pytest.raises(RuntimeError, match="already has one"):
        configure_tracing("doctrace-other", "none")
