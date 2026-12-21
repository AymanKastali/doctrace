"""The port the injection check scores through; the Hugging Face adapter implements it."""

from typing import Protocol


class InjectionClassifier(Protocol):
    @property
    def model_name(self) -> str:
        """The classifier model's identifier, recorded in every verdict."""
        ...

    def score_windows(self, text: str) -> list[float]:
        """The injection probability of each window of `text`, in order; at least one window."""
        ...
