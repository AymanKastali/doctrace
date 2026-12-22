from doctrace.steps.guard_input import BLOCKING_SCORE, INJECTION_LABEL, InjectionVerdict


def test_confident_injection_is_blocked():
    assert InjectionVerdict(label=INJECTION_LABEL, score=BLOCKING_SCORE).is_blocked


def test_unsure_injection_passes():
    assert not InjectionVerdict(label=INJECTION_LABEL, score=BLOCKING_SCORE - 0.01).is_blocked


def test_safe_label_passes():
    assert not InjectionVerdict(label="SAFE", score=0.99).is_blocked


def test_verdict_reports_whether_it_blocks():
    assert InjectionVerdict(label=INJECTION_LABEL, score=0.99).model_dump()["is_blocked"]
