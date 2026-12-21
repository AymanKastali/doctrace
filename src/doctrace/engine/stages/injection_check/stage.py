"""Injection check stage: a question → whether it is a prompt injection to block.

Every window of the question is scored and the highest score decides, so filler placed before
an injection cannot push it out of the classifier's view.
"""

from typing import TYPE_CHECKING

import structlog

from doctrace.core.timing import timed
from doctrace.engine.stages.injection_check.models import InjectionVerdict

if TYPE_CHECKING:
    from opentelemetry.trace import Tracer

    from doctrace.engine.ports.injection_classifier import InjectionClassifier
    from doctrace.engine.stages.injection_check.models import InjectionCheckInput

logger = structlog.get_logger(__name__)


class InjectionCheckStage:
    def __init__(self, classifier: InjectionClassifier, threshold: float, tracer: Tracer) -> None:
        self._classifier = classifier
        self._threshold = threshold
        self._tracer = tracer

    def __call__(self, check_input: InjectionCheckInput) -> InjectionVerdict:
        with self._tracer.start_as_current_span("chat.injection_check") as span:
            window_scores, elapsed_ms = timed(
                lambda: self._classifier.score_windows(check_input.question)
            )
            highest_score = max(window_scores)
            is_injection = highest_score >= self._threshold
            verdict = InjectionVerdict(
                blocked=is_injection,
                highest_window_score=highest_score,
                threshold=self._threshold,
                model_name=self._classifier.model_name,
                window_count=len(window_scores),
                elapsed_ms=elapsed_ms,
            )
            span.set_attributes(_span_attributes(verdict))
            _log_verdict(verdict)
            return verdict


def _span_attributes(verdict: InjectionVerdict) -> dict[str, bool | int | float | str]:
    return {
        "doctrace.injection_blocked": verdict.blocked,
        "doctrace.injection_score": verdict.highest_window_score,
        "doctrace.injection_threshold": verdict.threshold,
        "doctrace.injection_model": verdict.model_name,
        "doctrace.injection_window_count": verdict.window_count,
        "doctrace.injection_ms": verdict.elapsed_ms,
    }


def _log_verdict(verdict: InjectionVerdict) -> None:
    logger.info(
        "injection_checked",
        blocked=verdict.blocked,
        score=verdict.highest_window_score,
        threshold=verdict.threshold,
        window_count=verdict.window_count,
    )
