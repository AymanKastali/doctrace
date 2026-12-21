"""A PII detector for stage tests: returns the same entities for any text."""

from doctrace.engine.ports.pii_detector import PiiEntity


class FakePiiDetector:
    def __init__(self, entities: list[PiiEntity]) -> None:
        self._entities = entities

    def detect(self, text: str) -> list[PiiEntity]:  # noqa: ARG002 - same entities for any text
        return self._entities
