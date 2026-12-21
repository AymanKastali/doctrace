from pathlib import Path

import pytest
from pydantic import HttpUrl, ValidationError

from doctrace.engine.settings import (
    ChatSettings,
    EngineSettings,
    IndexingSettings,
    RetrievalSettings,
)

ENV_EXAMPLE = Path(__file__).resolve().parents[2] / ".env.example"


@pytest.fixture(autouse=True)
def _clear_doctrace_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for field in RetrievalSettings.model_fields | ChatSettings.model_fields:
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


def test_indexing_defaults() -> None:
    settings = IndexingSettings(_env_file=None, qdrant_api_key="k")
    assert settings.qdrant_collection == "chunks"
    assert settings.embedding_model == "qwen3-embedding:0.6b"
    assert settings.embedding_dimensions == 1024
    assert settings.embed_batch_size == 32
    assert settings.upsert_batch_size == 128


def test_indexing_requires_qdrant_api_key() -> None:
    with pytest.raises(ValidationError):
        IndexingSettings(_env_file=None)


def test_engine_settings_need_no_qdrant_key() -> None:
    settings = EngineSettings(_env_file=None)
    assert not hasattr(settings, "qdrant_api_key")


def test_indexing_reads_api_key_from_secrets_dir(tmp_path: Path) -> None:
    (tmp_path / "doctrace_qdrant_api_key").write_text("key-from-file")

    settings = IndexingSettings(_env_file=None, _secrets_dir=tmp_path)

    assert settings.qdrant_api_key.get_secret_value() == "key-from-file"


def test_every_indexing_setting_is_documented() -> None:
    documented = ENV_EXAMPLE.read_text().splitlines()
    for field in IndexingSettings.model_fields:
        prefix = f"DOCTRACE_{field.upper()}="
        assert any(line.startswith(prefix) for line in documented), prefix


def test_guardrail_defaults() -> None:
    settings = EngineSettings(_env_file=None)
    assert settings.injection_model_repo == "protectai/deberta-v3-base-prompt-injection-v2"
    assert settings.injection_model_revision == "90c9989b1a342275dd0d1a95aad283c04e075671"
    assert settings.injection_label == "INJECTION"
    assert settings.injection_score_threshold == 0.92
    assert settings.pii_score_threshold == 0.4
    assert settings.injection_model_dir == Path("models/injection-classifier")


def test_thresholds_must_be_probabilities() -> None:
    with pytest.raises(ValidationError):
        EngineSettings(_env_file=None, injection_score_threshold=1.5)
    with pytest.raises(ValidationError):
        EngineSettings(_env_file=None, pii_score_threshold=-0.1)


def test_chat_defaults() -> None:
    settings = ChatSettings(_env_file=None)
    assert settings.llm_model == "qwen3.5:9b"
    assert settings.llm_context_tokens == 8192
    assert settings.llm_timeout_seconds == 60
    assert settings.query_history_turns == 3
    assert settings.ollama_url == HttpUrl("http://127.0.0.1:11434")


def test_chat_limits() -> None:
    with pytest.raises(ValidationError):
        ChatSettings(_env_file=None, llm_context_tokens=0)
    with pytest.raises(ValidationError):
        ChatSettings(_env_file=None, llm_timeout_seconds=0)
    with pytest.raises(ValidationError):
        ChatSettings(_env_file=None, query_history_turns=-1)


def test_zero_history_turns_is_allowed() -> None:
    assert ChatSettings(_env_file=None, query_history_turns=0).query_history_turns == 0


def test_every_chat_setting_is_documented() -> None:
    documented = ENV_EXAMPLE.read_text().splitlines()
    for field in ChatSettings.model_fields:
        prefix = f"DOCTRACE_{field.upper()}="
        assert any(line.startswith(prefix) for line in documented), prefix


def test_retrieval_defaults() -> None:
    settings = RetrievalSettings(_env_file=None, qdrant_api_key="k")
    assert settings.retrieval_prefetch_limit == 20
    assert settings.retrieval_candidate_limit == 30


def test_retrieval_limits_are_positive() -> None:
    with pytest.raises(ValidationError):
        RetrievalSettings(_env_file=None, qdrant_api_key="k", retrieval_prefetch_limit=0)
    with pytest.raises(ValidationError):
        RetrievalSettings(_env_file=None, qdrant_api_key="k", retrieval_candidate_limit=0)


def test_every_retrieval_setting_is_documented() -> None:
    documented = ENV_EXAMPLE.read_text().splitlines()
    for field in RetrievalSettings.model_fields:
        prefix = f"DOCTRACE_{field.upper()}="
        assert any(line.startswith(prefix) for line in documented), prefix
