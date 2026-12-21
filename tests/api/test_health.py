import asyncio
import json
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind

from doctrace.api import app as app_module
from doctrace.api.app import create_app
from doctrace.api.ingestion_runtime import IngestionRuntime
from doctrace.api.readiness.probe import DependencyCheck, DependencyUnavailableError
from doctrace.api.settings import ApiSettings
from doctrace.core.settings import CoreSettings

from .ingestion_openers import no_ingestion

UNREACHABLE_URL = "http://127.0.0.1:1"


class OkCheck:
    def __init__(self, name: str) -> None:
        self.name = name

    async def check(self) -> None:
        return None


class FailingCheck:
    def __init__(self, name: str) -> None:
        self.name = name

    async def check(self) -> None:
        msg = "HTTP 503"
        raise DependencyUnavailableError(msg)


def _settings(**overrides: Any) -> ApiSettings:  # noqa: ANN401 - forwarded to ApiSettings
    return ApiSettings(
        _env_file=None, qdrant_api_key="test-key", postgres_password="test-pw", **overrides
    )


def _app(*args: Any, **kwargs: Any) -> FastAPI:  # noqa: ANN401 - forwarded to create_app
    return create_app(*args, open_ingestion=no_ingestion, **kwargs)


def _all_ok_checks() -> list[DependencyCheck]:
    return [OkCheck("ollama"), OkCheck("qdrant"), OkCheck("postgres")]


def test_live_returns_ok() -> None:
    app = _app(_settings(), TracerProvider(), _all_ok_checks())
    with TestClient(app) as client:
        response = client.get("/health/live")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_live_emits_one_server_span_matching_the_log(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    with TestClient(_app(_settings(log_format="json"), provider, [])) as client:
        client.get("/health/live")

    server_spans = [s for s in exporter.get_finished_spans() if s.kind is SpanKind.SERVER]
    assert len(server_spans) == 1
    [server_span] = server_spans
    assert server_span.context is not None
    logged = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    health = next(record for record in logged if record["event"] == "liveness_checked")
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

    with TestClient(
        app_module.create_app(_settings(), readiness_checks=[], open_ingestion=no_ingestion)
    ) as client:
        assert client.get("/health/live").status_code == 200
    assert service_names == ["doctrace-api"]


def test_ready_all_ok() -> None:
    with TestClient(_app(_settings(), TracerProvider(), _all_ok_checks())) as client:
        response = client.get("/health/ready")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert set(body["dependencies"]) == {"ollama", "qdrant", "postgres"}


def test_ready_one_down_returns_503() -> None:
    checks = [OkCheck("ollama"), FailingCheck("qdrant"), OkCheck("postgres")]
    with TestClient(_app(_settings(), TracerProvider(), checks)) as client:
        response = client.get("/health/ready")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "unavailable"
    assert body["dependencies"]["qdrant"]["error"] == "HTTP 503"


def test_ready_with_real_wiring_and_nothing_running() -> None:
    settings = _settings(
        ollama_url=UNREACHABLE_URL,
        qdrant_url=UNREACHABLE_URL,
        postgres_port=1,
        health_timeout_seconds=1.0,
    )
    with TestClient(_app(settings, TracerProvider())) as client:
        started = time.perf_counter()
        response = client.get("/health/ready")
        elapsed_seconds = time.perf_counter() - started

    assert response.status_code == 503
    dependencies = response.json()["dependencies"]
    assert set(dependencies) == {"ollama", "qdrant", "postgres"}
    assert all(d["status"] == "unavailable" for d in dependencies.values())
    assert elapsed_seconds < 2


def test_old_health_path_is_gone() -> None:
    with TestClient(_app(_settings(), TracerProvider(), [])) as client:
        assert client.get("/health").status_code == 404


def test_live_is_503_when_worker_task_done() -> None:
    @asynccontextmanager
    async def stopped_worker(*_collaborators: object) -> AsyncGenerator[IngestionRuntime]:
        async def finish_at_once() -> None:
            return None

        worker_task = asyncio.create_task(finish_at_once())
        await worker_task
        yield IngestionRuntime(document_service=None, worker_task=worker_task)  # ty: ignore[invalid-argument-type]

    app = create_app(_settings(), TracerProvider(), [], open_ingestion=stopped_worker)
    with TestClient(app) as client:
        response = client.get("/health/live")

    assert response.status_code == 503
    assert response.json() == {"status": "unavailable"}
