"""The port PII detection finds personal data through; the Presidio adapter implements it."""

from typing import Protocol

from doctrace.engine.frozen_model import FrozenModel


class PiiEntity(FrozenModel):
    """One detected entity: its type, where it sits in the question, and how sure the detector is.

    Offsets, never the matched text, so the value itself is never copied into results or logs.
    """

    entity_type: str
    start: int
    end: int
    score: float


class PiiDetector(Protocol):
    def detect(self, text: str) -> list[PiiEntity]:
        """The PII entities found in `text`, ordered by where they start."""
        ...
