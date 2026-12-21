"""Measures how long a step takes, for the per-stage timings every pipeline run reports."""

import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

MILLISECONDS_PER_SECOND = 1000


def timed[T](operation: Callable[[], T]) -> tuple[T, float]:
    """The operation's result and how long it took, in milliseconds."""
    started = time.perf_counter()
    result = operation()
    elapsed_ms = (time.perf_counter() - started) * MILLISECONDS_PER_SECOND
    return result, elapsed_ms
