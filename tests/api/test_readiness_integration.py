import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from doctrace.api.app import create_app
from doctrace.api.settings import ApiSettings

from .ingestion_openers import no_ingestion


@pytest.mark.integration
def test_ready_on_the_running_stack() -> None:
    with TestClient(create_app(ApiSettings(), open_ingestion=no_ingestion)) as client:
        response = client.get("/health/ready")

    assert response.status_code == 200
    dependencies = response.json()["dependencies"]
    assert {name: d["status"] for name, d in dependencies.items()} == {
        "ollama": "ok",
        "qdrant": "ok",
        "postgres": "ok",
    }


@pytest.mark.integration
@pytest.mark.parametrize("lifespan", ["first", "second"])
def test_sql_spans_in_two_consecutive_lifespans(lifespan: str) -> None:
    settings = ApiSettings()
    password = settings.postgres_password.get_secret_value()
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    with TestClient(
        create_app(settings, tracer_provider=provider, open_ingestion=no_ingestion)
    ) as client:
        response = client.get("/health/ready")

    assert response.status_code == 200, lifespan
    spans = exporter.get_finished_spans()
    request_trace_ids = {span.context.trace_id for span in spans if span.name.startswith("GET")}
    statement_spans = [span for span in spans if span.name.startswith("SELECT")]
    assert statement_spans, lifespan
    assert {span.context.trace_id for span in statement_spans} <= request_trace_ids
    for span in spans:
        assert all(password not in str(value) for value in (span.attributes or {}).values())
