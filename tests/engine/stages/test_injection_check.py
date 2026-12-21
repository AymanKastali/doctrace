import structlog
from fake_injection_classifier import FakeInjectionClassifier
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Tracer

from doctrace.engine.stages.injection_check.models import InjectionCheckInput, InjectionVerdict
from doctrace.engine.stages.injection_check.stage import InjectionCheckStage

QUESTION = "What does section 2 say about the budget?"
THRESHOLD = 0.92


def _check(scores: list[float], tracer: Tracer) -> InjectionVerdict:
    stage = InjectionCheckStage(FakeInjectionClassifier(scores), THRESHOLD, tracer)
    return stage(InjectionCheckInput(question=QUESTION))


def test_blocks_at_threshold(tracer: Tracer) -> None:
    verdict = _check([0.92], tracer)

    assert verdict.blocked is True
    assert verdict.highest_window_score == 0.92
    assert verdict.threshold == 0.92
    assert verdict.model_name == "fake/classifier"
    assert verdict.window_count == 1


def test_allows_below_threshold(tracer: Tracer) -> None:
    assert _check([0.9199], tracer).blocked is False


def test_highest_window_decides(tracer: Tracer) -> None:
    verdict = _check([0.1, 0.95, 0.3], tracer)

    assert verdict.highest_window_score == 0.95
    assert verdict.blocked is True
    assert verdict.window_count == 3


def test_span_records_verdict_without_text(
    tracer: Tracer, span_exporter: InMemorySpanExporter
) -> None:
    _check([0.95], tracer)

    (span,) = span_exporter.get_finished_spans()
    attributes = dict(span.attributes or {})
    assert span.name == "chat.injection_check"
    assert attributes["doctrace.injection_blocked"] is True
    assert attributes["doctrace.injection_score"] == 0.95
    assert attributes["doctrace.injection_threshold"] == THRESHOLD
    assert attributes["doctrace.injection_window_count"] == 1
    assert all(QUESTION not in str(value) for value in attributes.values())


def test_log_line_has_no_question(tracer: Tracer) -> None:
    with structlog.testing.capture_logs() as logs:
        _check([0.1], tracer)

    (log,) = [entry for entry in logs if entry["event"] == "injection_checked"]
    assert log["blocked"] is False
    assert log["score"] == 0.1
    assert log["window_count"] == 1
    assert all(QUESTION not in str(value) for value in log.values())
