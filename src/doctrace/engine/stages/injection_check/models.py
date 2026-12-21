from doctrace.engine.frozen_model import FrozenModel
from doctrace.engine.questions import Question


class InjectionCheckInput(FrozenModel):
    question: Question


class InjectionVerdict(FrozenModel):
    """Whether the question is blocked, and the score, threshold and model that decided it."""

    blocked: bool
    highest_window_score: float
    threshold: float
    model_name: str
    window_count: int
    elapsed_ms: float
