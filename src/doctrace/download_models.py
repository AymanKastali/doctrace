"""Downloads every local model once (`make models`); the app then runs fully offline."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import ollama
from docling.utils import model_downloader
from huggingface_hub import snapshot_download

from doctrace.settings import Settings

if TYPE_CHECKING:
    from pathlib import Path

# Weights as safetensors plus tokenizer files only: never pickles or ONNX exports.
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
# Both the injection classifier and the reranker are sequence classifiers.
SEQUENCE_CLASSIFIER_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "sentencepiece.bpe.model",
)


@dataclass(frozen=True)
class PinnedModel:
    repo: str
    revision: str  # a commit, so a download is reproducible
    files: tuple[str, ...]
    directory: Path


def main() -> None:
    settings = Settings()
    # First, so a stopped Ollama fails before the other downloads start.
    _pull_ollama_models(settings)
    _download_docling_models(settings)
    _download_hugging_face_models(settings)


def _pull_ollama_models(settings: Settings) -> None:
    client = ollama.Client(host=str(settings.ollama_url))
    for model_name in (settings.llm_model, settings.embedding_model):
        client.pull(model_name)


def _download_docling_models(settings: Settings) -> None:
    model_downloader.download_models(
        output_dir=settings.docling_models_dir,
        with_layout=True,
        with_tableformer=True,
        with_form_field_classifier=False,
        with_code_formula=False,
        with_picture_classifier=False,
        with_rapidocr=False,
    )


def _download_hugging_face_models(settings: Settings) -> None:
    for model in _hugging_face_models(settings):
        snapshot_download(
            model.repo,
            revision=model.revision,
            local_dir=model.directory,
            allow_patterns=list(model.files),
        )


def _hugging_face_models(settings: Settings) -> list[PinnedModel]:
    return [
        # Only the tokenizer: the chunker counts tokens as the embedding model does.
        PinnedModel(
            repo="Qwen/Qwen3-Embedding-0.6B",
            revision="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
            files=TOKENIZER_FILES,
            directory=settings.tokenizer_dir,
        ),
        PinnedModel(
            repo="protectai/deberta-v3-base-prompt-injection-v2",
            revision="90c9989b1a342275dd0d1a95aad283c04e075671",
            files=SEQUENCE_CLASSIFIER_FILES,
            directory=settings.injection_classifier_dir,
        ),
        PinnedModel(
            repo="BAAI/bge-reranker-v2-m3",
            revision="953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
            files=SEQUENCE_CLASSIFIER_FILES,
            directory=settings.reranker_dir,
        ),
    ]


if __name__ == "__main__":
    main()
