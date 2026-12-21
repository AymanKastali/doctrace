import structlog
from fake_pii_detector import FakePiiDetector
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Tracer

from doctrace.engine.ports.pii_detector import PiiEntity
from doctrace.engine.stages.pii_detection.models import PiiDetectionInput, PiiDetectionResult
from doctrace.engine.stages.pii_detection.stage import PiiDetectionStage

QUESTION = "Mail jane.doe@example.com or call 212-555-0123 about the contract."
EMAIL = PiiEntity(entity_type="EMAIL_ADDRESS", start=5, end=25, score=1.0)
PHONE = PiiEntity(entity_type="PHONE_NUMBER", start=34, end=46, score=0.4)


def _detect(entities: list[PiiEntity], tracer: Tracer) -> PiiDetectionResult:
    stage = PiiDetectionStage(FakePiiDetector(entities), tracer)
    return stage(PiiDetectionInput(question=QUESTION))


def test_entities_pass_through(tracer: Tracer) -> None:
    assert _detect([EMAIL], tracer).entities == [EMAIL]


def test_no_entities(tracer: Tracer) -> None:
    assert _detect([], tracer).entities == []


def test_span_records_types_not_text(tracer: Tracer, span_exporter: InMemorySpanExporter) -> None:
    _detect([PHONE, EMAIL], tracer)

    (span,) = span_exporter.get_finished_spans()
    attributes = dict(span.attributes or {})
    assert span.name == "chat.pii_detection"
    assert attributes["doctrace.pii_entity_count"] == 2
    assert attributes["doctrace.pii_entity_types"] == ("EMAIL_ADDRESS", "PHONE_NUMBER")
    assert all(QUESTION not in str(value) for value in attributes.values())
    assert all("jane.doe" not in str(value) for value in attributes.values())


def test_log_line_has_no_text(tracer: Tracer) -> None:
    with structlog.testing.capture_logs() as logs:
        _detect([PHONE, EMAIL], tracer)

    (log,) = [entry for entry in logs if entry["event"] == "pii_detected"]
    assert log["entity_count"] == 2
    assert log["entity_types"] == ["EMAIL_ADDRESS", "PHONE_NUMBER"]
    assert all(QUESTION not in str(value) for value in log.values())
    assert all("jane.doe" not in str(value) for value in log.values())
