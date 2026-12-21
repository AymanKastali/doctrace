"""Downloads Hugging Face Hub files once, at their pinned revisions, allow-listed files only."""

from typing import TYPE_CHECKING

import structlog
from huggingface_hub import snapshot_download

if TYPE_CHECKING:
    from pathlib import Path

    from doctrace.engine.settings import EngineSettings

EMBEDDING_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")

# Weights as safetensors and the tokenizer; never pickles (`training_args.bin`) or ONNX exports.
INJECTION_MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
)

logger = structlog.get_logger(__name__)


def download_embedding_tokenizer(settings: EngineSettings) -> None:
    """The tokenizer files at the pinned revision, without the model weights."""
    _download_pinned_files(
        settings.tokenizer_repo,
        settings.tokenizer_revision,
        settings.tokenizer_dir,
        EMBEDDING_TOKENIZER_FILES,
    )


def download_injection_classifier(settings: EngineSettings) -> None:
    _download_pinned_files(
        settings.injection_model_repo,
        settings.injection_model_revision,
        settings.injection_model_dir,
        INJECTION_MODEL_FILES,
    )


def _download_pinned_files(
    repo: str, revision: str, directory: Path, file_names: tuple[str, ...]
) -> None:
    snapshot_download(repo, revision=revision, local_dir=directory, allow_patterns=list(file_names))
    logger.info("model_files_ready", repo=repo, revision=revision, directory=str(directory))
