"""Scores a question with a Hugging Face sequence classifier, loaded once from disk, on CPU."""

from typing import TYPE_CHECKING

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from doctrace.engine.adapters.model_files import DOWNLOAD_HINT, require_downloaded

if TYPE_CHECKING:
    from pathlib import Path

    from transformers import BatchEncoding, PreTrainedTokenizerBase

    from doctrace.engine.settings import EngineSettings

WINDOW_OVERLAP_TOKENS = 64


class InjectionLabelNotFoundError(ValueError):
    """The configured injection label is not one of the classifier's labels."""


class HuggingFaceInjectionClassifier:
    def __init__(self, settings: EngineSettings) -> None:
        model_dir = settings.injection_model_dir
        require_downloaded(model_dir)
        self._model_name = settings.injection_model_repo
        self._tokenizer = _load_tokenizer(model_dir)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True
        ).eval()
        self._injection_label_index = _injection_label_index(
            self._model.config.label2id, settings.injection_label
        )
        # The tokenizer's own `model_max_length` is a placeholder; the model's limit is real.
        self._window_length = self._model.config.max_position_embeddings

    @property
    def model_name(self) -> str:
        return self._model_name

    def score_windows(self, text: str) -> list[float]:
        batch = self._windows_batch(text)
        with torch.inference_mode():
            logits = self._model(**batch).logits
        probabilities = logits.softmax(dim=-1)
        return probabilities[:, self._injection_label_index].tolist()

    def _windows_batch(self, text: str) -> BatchEncoding:
        """Every window of the text, special tokens included, padded into one batch.

        Overflowing tokens start a new window instead of being truncated, so none goes unscored.
        """
        batch = self._tokenizer(
            text,
            truncation=True,
            max_length=self._window_length,
            stride=WINDOW_OVERLAP_TOKENS,
            return_overflowing_tokens=True,
            padding=True,
            return_tensors="pt",
        )
        del batch["overflow_to_sample_mapping"]  # bookkeeping, not a model input
        return batch


def _load_tokenizer(model_dir: Path) -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tokenizer is None:
        message = f"no tokenizer found in {model_dir}: {DOWNLOAD_HINT}"
        raise FileNotFoundError(message)
    return tokenizer


def _injection_label_index(labels_to_index: dict[str, int], injection_label: str) -> int:
    if injection_label not in labels_to_index:
        message = (
            f"injection label {injection_label!r} is not one of the classifier's labels "
            f"{sorted(labels_to_index)}: set DOCTRACE_INJECTION_LABEL to the model's label"
        )
        raise InjectionLabelNotFoundError(message)
    return labels_to_index[injection_label]
