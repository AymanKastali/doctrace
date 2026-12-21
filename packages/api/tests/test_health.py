import json

import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind

from doctrace_api import app as app_module
from doctrace_api.app import create_app
from doctrace_core.settings import CoreSettings


def test_health_returns_ok() -> None:
    client = TestClient(create_app(CoreSettings(_env_file=None), TracerProvider()))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_emits_one_server_span_matching_the_log(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    settings = CoreSettings(_env_file=None, log_format="json")

    TestClient(create_app(settings, provider)).get("/health")

    server_spans = [s for s in exporter.get_finished_spans() if s.kind is SpanKind.SERVER]
    assert len(server_spans) == 1
    [server_span] = server_spans
    assert server_span.context is not None
    logged = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    health = next(record for record in logged if record["event"] == "health_checked")
    assert health["trace_id"] == format(server_span.context.trace_id, "032x")


def test_without_a_provider_the_app_configures_observability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = TracerProvider()
    service_names: list[str] = []

    def fake_configure_observability(service_name: str, _settings: CoreSettings) -> TracerProvider:
        service_names.append(service_name)
        return provider

    monkeypatch.setattr(app_module, "configure_observability", fake_configure_observability)

    client = TestClient(app_module.create_app(CoreSettings(_env_file=None)))

    assert client.get("/health").status_code == 200
    assert service_names == ["doctrace-api"]
