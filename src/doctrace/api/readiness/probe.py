"""Readiness probe: runs every dependency check concurrently, each under its own timeout."""

import asyncio
import time
from typing import TYPE_CHECKING, Literal, Protocol

from opentelemetry.trace import Status, StatusCode
from pydantic import BaseModel

if TYPE_CHECKING:
    from collections.abc import Sequence

    from opentelemetry.trace import Tracer

MILLISECONDS_PER_SECOND = 1000
TIMEOUT_REASON = "timeout"

type Availability = Literal["ok", "unavailable"]


class DependencyUnavailableError(Exception):
    """A dependency answered badly or not at all; `reason` is short and safe to show."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class DependencyCheck(Protocol):
    """One dependency the API needs, checked by name."""

    @property
    def name(self) -> str: ...

    async def check(self) -> None:
        """Return if the dependency is usable; raise `DependencyUnavailableError` if not."""
        ...


class DependencyStatus(BaseModel):
    """One check's outcome.

    `latency_ms` is wall-clock time, timeouts included; `error` is set only when unavailable.
    """

    status: Availability
    latency_ms: float
    error: str | None = None

    @property
    def is_available(self) -> bool:
        return self.status == "ok"


class ReadinessReport(BaseModel):
    """Every dependency's outcome; `status` is ok only when every dependency is."""

    status: Availability
    dependencies: dict[str, DependencyStatus]

    @property
    def is_ready(self) -> bool:
        return self.status == "ok"

    @property
    def unavailable_dependencies(self) -> list[str]:
        return [name for name, outcome in self.dependencies.items() if not outcome.is_available]


async def check_readiness(
    checks: Sequence[DependencyCheck], timeout_seconds: float, tracer: Tracer
) -> ReadinessReport:
    """Report each dependency; any exception other than an outage is a bug and propagates."""
    async with asyncio.TaskGroup() as group:
        pending_statuses = {
            check.name: group.create_task(_run_check(check, timeout_seconds, tracer))
            for check in checks
        }
    dependencies = {name: task.result() for name, task in pending_statuses.items()}
    every_dependency_available = all(outcome.is_available for outcome in dependencies.values())
    overall_availability: Availability = "ok" if every_dependency_available else "unavailable"
    return ReadinessReport(status=overall_availability, dependencies=dependencies)


async def _run_check(
    check: DependencyCheck, timeout_seconds: float, tracer: Tracer
) -> DependencyStatus:
    with tracer.start_as_current_span(f"readiness.{check.name}") as span:
        started = time.perf_counter()
        failure_reason = await _failure_reason(check, timeout_seconds)
        latency_ms = (time.perf_counter() - started) * MILLISECONDS_PER_SECOND
        if failure_reason is None:
            return DependencyStatus(status="ok", latency_ms=latency_ms)
        span.set_status(Status(StatusCode.ERROR))
        span.set_attribute("readiness.error", failure_reason)
        return DependencyStatus(status="unavailable", latency_ms=latency_ms, error=failure_reason)


async def _failure_reason(check: DependencyCheck, timeout_seconds: float) -> str | None:
    """Run the check; return why it failed, or None when it passed."""
    try:
        async with asyncio.timeout(timeout_seconds):
            await check.check()
    except TimeoutError:
        return TIMEOUT_REASON
    except DependencyUnavailableError as error:
        return error.reason
    return None
