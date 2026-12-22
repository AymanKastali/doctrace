"""Input guardrail: block prompt-injection attempts with a small local classifier (CPU)."""

from typing import TYPE_CHECKING

from pydantic import BaseModel, computed_field
from transformers import pipeline

if TYPE_CHECKING:
    from pathlib import Path

    from transformers import TextClassificationPipeline

INJECTION_LABEL = "INJECTION"
# High on purpose: blocking a genuine question costs more than letting a weak attempt through,
# since the answer is still limited to the PDF's own text and checked afterwards.
BLOCKING_SCORE = 0.92


class InjectionVerdict(BaseModel):
    label: str
    score: float

    @computed_field
    @property
    def is_blocked(self) -> bool:
        is_injection_label = self.label == INJECTION_LABEL
        is_confident = self.score >= BLOCKING_SCORE
        return is_injection_label and is_confident


def create_injection_classifier(model_dir: Path) -> TextClassificationPipeline:
    return pipeline("text-classification", model=str(model_dir), device="cpu")


def check_injection(classifier: TextClassificationPipeline, question: str) -> InjectionVerdict:
    # shortcut: text past the model's 512 tokens is not scored; fine for chat questions.
    [top_prediction] = classifier(question, truncation=True)
    label, score = top_prediction["label"], top_prediction["score"]
    return InjectionVerdict(label=label, score=score)
