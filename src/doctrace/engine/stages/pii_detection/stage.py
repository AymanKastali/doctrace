"""PII detection stage: a question → the personal data it contains, reported, never redacted."""

from typing import TYPE_CHECKING

import structlog

from doctrace.core.timing import timed
from doctrace.engine.stages.pii_detection.models import PiiDetectionResult

if TYPE_CHECKING:
    from opentelemetry.trace import Tracer

    from doctrace.engine.ports.pii_detector import PiiDetector
    from doctrace.engine.stages.pii_detection.models import PiiDetectionInput

logger = structlog.get_logger(__name__)


class PiiDetectionStage:
    def __init__(self, detector: PiiDetector, tracer: Tracer) -> None:
        self._detector = detector
        self._tracer = tracer

    def __call__(self, detection_input: PiiDetectionInput) -> PiiDetectionResult:
        with self._tracer.start_as_current_span("chat.pii_detection") as span:
            entities, elapsed_ms = timed(lambda: self._detector.detect(detection_input.question))
            result = PiiDetectionResult(entities=entities, elapsed_ms=elapsed_ms)
            span.set_attributes(_span_attributes(result))
            _log_result(result)
            return result


def _span_attributes(result: PiiDetectionResult) -> dict[str, int | float | list[str]]:
    return {
        "doctrace.pii_entity_count": len(result.entities),
        "doctrace.pii_entity_types": _entity_types(result),
        "doctrace.pii_ms": result.elapsed_ms,
    }


def _entity_types(result: PiiDetectionResult) -> list[str]:
    """The distinct entity types found, sorted; never the matched text."""
    return sorted({entity.entity_type for entity in result.entities})


def _log_result(result: PiiDetectionResult) -> None:
    logger.info(
        "pii_detected",
        entity_count=len(result.entities),
        entity_types=_entity_types(result),
    )
