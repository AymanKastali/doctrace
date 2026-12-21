from doctrace.engine.frozen_model import FrozenModel
from doctrace.engine.ports.pii_detector import PiiEntity
from doctrace.engine.questions import Question


class PiiDetectionInput(FrozenModel):
    question: Question


class PiiDetectionResult(FrozenModel):
    """The PII found in the question; nothing is redacted, the question continues as typed."""

    entities: list[PiiEntity]
    elapsed_ms: float
