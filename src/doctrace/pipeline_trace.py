"""Records what each pipeline step produced and how long it took, so the UI can show it."""

from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Generator

MILLISECONDS_PER_SECOND = 1000


@dataclass
class Step:
    name: str
    elapsed_ms: float = 0.0
    output: dict[str, Any] = field(default_factory=dict)


@dataclass
class Trace:
    steps: list[Step] = field(default_factory=list)

    @contextmanager
    def step(self, name: str) -> Generator[dict[str, Any]]:
        """Time the block; whatever it puts in the yielded dict is shown as the step's output."""
        recorded_step = Step(name)
        started = perf_counter()
        yield recorded_step.output
        recorded_step.elapsed_ms = (perf_counter() - started) * MILLISECONDS_PER_SECOND
        self.steps.append(recorded_step)
