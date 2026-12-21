"""An injection classifier for stage tests: returns the same window scores for any text."""


class FakeInjectionClassifier:
    def __init__(self, scores: list[float], model_name: str = "fake/classifier") -> None:
        self._scores = scores
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def score_windows(self, text: str) -> list[float]:  # noqa: ARG002 - same scores for any text
        return self._scores
