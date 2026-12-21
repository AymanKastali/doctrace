"""Downloads every offline model once: Docling's, the embedding tokenizer and the classifier.

Run with `make models` (compose: `models-init`). Each download skips files already on disk.
"""

from doctrace.core.logging_config import configure_logging
from doctrace.engine.adapters.docling.download import download_document_models
from doctrace.engine.adapters.huggingface.download import (
    download_embedding_tokenizer,
    download_injection_classifier,
)
from doctrace.engine.settings import EngineSettings


def main() -> None:
    settings = EngineSettings()
    configure_logging(settings.log_level, settings.log_format)
    download_document_models(settings)
    download_embedding_tokenizer(settings)
    download_injection_classifier(settings)


if __name__ == "__main__":
    main()
