import asyncio
import time

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode, Tracer

from doctrace_api.readiness.probe import DependencyUnavailableError, check_readiness

pytestmark = pytest.mark.anyio


class OkCheck:
    def __init__(self, name: str, delay_seconds: float = 0.0) -> None:
        self.name = name
        self._delay_seconds = delay_seconds

    async def check(self) -> None:
        await asyncio.sleep(self._delay_seconds)


class FailingCheck:
    def __init__(self, name: str, reason: str) -> None:
        self.name = name
        self._reason = reason

    async def check(self) -> None:
        raise DependencyUnavailableError(self._reason)


class HangingCheck:
    def __init__(self, name: str) -> None:
        self.name = name

    async def check(self) -> None:
        await asyncio.Event().wait()


class BrokenCheck:
    name = "broken"

    async def check(self) -> None:
        msg = "bug"
        raise RuntimeError(msg)


def _tracer() -> Tracer:
    return TracerProvider().get_tracer(__name__)


async def test_all_ok() -> None:
    report = await check_readiness([OkCheck("ollama"), OkCheck("qdrant")], 1.0, _tracer())

    assert report.status == "ok"
    assert set(report.dependencies) == {"ollama", "qdrant"}
    assert all(d.status == "ok" and d.error is None for d in report.dependencies.values())


async def test_one_failing_names_it() -> None:
    checks = [OkCheck("ollama"), FailingCheck("qdrant", "HTTP 503"), OkCheck("postgres")]

    report = await check_readiness(checks, 1.0, _tracer())

    assert report.status == "unavailable"
    assert report.dependencies["qdrant"].status == "unavailable"
    assert report.dependencies["qdrant"].error == "HTTP 503"
    assert report.dependencies["ollama"].status == "ok"
    assert report.dependencies["postgres"].status == "ok"


async def test_hanging_check_times_out_within_budget() -> None:
    started = time.perf_counter()

    report = await check_readiness([HangingCheck("qdrant"), OkCheck("ollama")], 0.1, _tracer())

    assert time.perf_counter() - started < 0.5
    assert report.dependencies["qdrant"].error == "timeout"
    assert report.dependencies["ollama"].status == "ok"


async def test_checks_run_concurrently() -> None:
    checks = [OkCheck(name, delay_seconds=0.1) for name in ("ollama", "qdrant", "postgres")]
    started = time.perf_counter()

    await check_readiness(checks, 1.0, _tracer())

    assert time.perf_counter() - started < 0.25


async def test_each_check_gets_a_span() -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    checks = [OkCheck("ollama"), FailingCheck("qdrant", "HTTP 401"), OkCheck("postgres")]

    await check_readiness(checks, 1.0, provider.get_tracer(__name__))

    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert set(spans) == {"readiness.ollama", "readiness.qdrant", "readiness.postgres"}
    assert spans["readiness.qdrant"].status.status_code is StatusCode.ERROR
    assert spans["readiness.qdrant"].attributes == {"readiness.error": "HTTP 401"}
    assert spans["readiness.ollama"].status.status_code is not StatusCode.ERROR


async def test_unexpected_exception_propagates() -> None:
    with pytest.RaisesGroup(RuntimeError):
        await check_readiness([OkCheck("ollama"), BrokenCheck()], 1.0, _tracer())


async def test_report_names_unavailable_dependencies() -> None:
    checks = [OkCheck("ollama"), FailingCheck("qdrant", "HTTP 503"), HangingCheck("postgres")]

    report = await check_readiness(checks, 0.1, _tracer())

    assert report.unavailable_dependencies == ["qdrant", "postgres"]


async def test_report_is_ready_only_when_every_dependency_is_available() -> None:
    ready = await check_readiness([OkCheck("ollama")], 1.0, _tracer())
    not_ready = await check_readiness(
        [OkCheck("ollama"), FailingCheck("qdrant", "HTTP 503")], 1.0, _tracer()
    )

    assert ready.is_ready
    assert ready.dependencies["ollama"].is_available
    assert not not_ready.is_ready
    assert not not_ready.dependencies["qdrant"].is_available
