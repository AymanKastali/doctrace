"""Downloads Docling's layout and table models once, skipping files already on disk."""

from typing import TYPE_CHECKING

import structlog
from docling.utils import model_downloader

if TYPE_CHECKING:
    from doctrace.engine.settings import EngineSettings

logger = structlog.get_logger(__name__)


def download_document_models(settings: EngineSettings) -> None:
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
