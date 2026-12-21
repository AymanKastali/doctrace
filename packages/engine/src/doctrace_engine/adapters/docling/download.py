"""Downloads Docling's layout and table models and the embedding tokenizer, once.

Run with `make models`. Both downloads skip files already on disk.
"""

import structlog
from docling.utils import model_downloader
from huggingface_hub import snapshot_download

from doctrace_core.logging_config import configure_logging
from doctrace_engine.settings import EngineSettings

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")

logger = structlog.get_logger(__name__)


def main() -> None:
    settings = EngineSettings()
    configure_logging(settings.log_level, settings.log_format)
    download_models(settings)


def download_models(settings: EngineSettings) -> None:
    _download_docling_models(settings)
    _download_tokenizer(settings)


def _download_docling_models(settings: EngineSettings) -> None:
    """Layout and table models only: OCR and enrichment models stay off."""
    model_downloader.download_models(
        output_dir=settings.docling_models_dir,
        with_layout=True,
        with_tableformer=True,
        with_form_field_classifier=False,
        with_code_formula=False,
        with_picture_classifier=False,
        with_rapidocr=False,
    )
    logger.info("docling_models_ready", directory=str(settings.docling_models_dir))


def _download_tokenizer(settings: EngineSettings) -> None:
    """The tokenizer files at the pinned revision, without the model weights."""
    snapshot_download(
        settings.tokenizer_repo,
        revision=settings.tokenizer_revision,
        local_dir=settings.tokenizer_dir,
        allow_patterns=list(TOKENIZER_FILES),
    )
    logger.info(
        "tokenizer_ready",
        repo=settings.tokenizer_repo,
        revision=settings.tokenizer_revision,
        directory=str(settings.tokenizer_dir),
    )


if __name__ == "__main__":
    main()
