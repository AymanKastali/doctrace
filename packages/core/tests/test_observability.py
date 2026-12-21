import json

import pytest
import structlog
from opentelemetry.sdk.trace import TracerProvider

from doctrace_core import observability
from doctrace_core.settings import CoreSettings


def test_configures_logging_and_returns_the_tracing_provider(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    provider = TracerProvider()
    calls: list[tuple[str, str]] = []

    def fake_configure_tracing(service_name: str, exporter: str) -> TracerProvider:
        calls.append((service_name, exporter))
        return provider

    monkeypatch.setattr(observability, "configure_tracing", fake_configure_tracing)
    settings = CoreSettings(_env_file=None, log_format="json", trace_exporter="none")

    returned = observability.configure_observability("doctrace-test", settings)

    assert returned is provider
    assert calls == [("doctrace-test", "none")]
    structlog.get_logger("t").info("probe")
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["event"] == "probe"
