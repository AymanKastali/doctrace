from pathlib import Path

import pytest
from pydantic import ValidationError

from doctrace_engine.settings import EngineSettings

ENV_EXAMPLE = Path(__file__).resolve().parents[3] / ".env.example"


@pytest.fixture(autouse=True)
def _clear_doctrace_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for field in EngineSettings.model_fields:
        monkeypatch.delenv(f"DOCTRACE_{field.upper()}", raising=False)


def test_defaults() -> None:
    settings = EngineSettings(_env_file=None)
    assert settings.models_dir == Path("models")
    assert settings.tokenizer_repo == "Qwen/Qwen3-Embedding-0.6B"
    assert settings.tokenizer_revision == "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    assert settings.chunk_max_tokens == 512
    assert settings.parse_timeout_seconds == 300
    assert settings.parse_threads == 4
    assert settings.docling_models_dir == Path("models/docling")
    assert settings.tokenizer_dir == Path("models/tokenizer")


def test_every_setting_is_documented() -> None:
    documented = ENV_EXAMPLE.read_text().splitlines()
    for field in EngineSettings.model_fields:
        prefix = f"DOCTRACE_{field.upper()}="
        assert any(line.startswith(prefix) for line in documented), prefix


def test_rejects_non_positive_chunk_size() -> None:
    with pytest.raises(ValidationError):
        EngineSettings(_env_file=None, chunk_max_tokens=0)
