from pathlib import Path

import pytest

from doctrace.engine.adapters.docling.converter import DoclingPdfConverter
from doctrace.engine.adapters.docling.tokenizer import load_embedding_tokenizer
from doctrace.engine.adapters.huggingface.classifier import HuggingFaceInjectionClassifier
from doctrace.engine.settings import EngineSettings


def test_missing_models_name_make_models(tmp_path: Path) -> None:
    settings = EngineSettings(_env_file=None, models_dir=tmp_path)

    with pytest.raises(FileNotFoundError, match="make models"):
        DoclingPdfConverter(settings)
    with pytest.raises(FileNotFoundError, match="make models"):
        load_embedding_tokenizer(settings)
    with pytest.raises(FileNotFoundError, match="make models"):
        HuggingFaceInjectionClassifier(settings)
