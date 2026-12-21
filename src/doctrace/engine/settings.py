"""Engine settings: offline models, parsing and chunking limits, guardrails, the index and chat."""

from pathlib import Path

from pydantic import Field, HttpUrl, NonNegativeInt, PositiveFloat, PositiveInt, SecretStr

from doctrace.core.settings import CoreSettings


class EngineSettings(CoreSettings):
    """Model locations and pipeline limits, read from `DOCTRACE_*` environment variables."""

    models_dir: Path = Path("models")
    tokenizer_repo: str = "Qwen/Qwen3-Embedding-0.6B"
    tokenizer_revision: str = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    chunk_max_tokens: PositiveInt = 512
    parse_timeout_seconds: PositiveFloat = 300
    parse_threads: PositiveInt = 4
    injection_model_repo: str = "protectai/deberta-v3-base-prompt-injection-v2"
    injection_model_revision: str = "90c9989b1a342275dd0d1a95aad283c04e075671"
    injection_label: str = "INJECTION"
    injection_score_threshold: float = Field(default=0.92, ge=0, le=1)
    pii_score_threshold: float = Field(default=0.4, ge=0, le=1)

    @property
    def docling_models_dir(self) -> Path:
        return self.models_dir / "docling"

    @property
    def tokenizer_dir(self) -> Path:
        return self.models_dir / "tokenizer"

    @property
    def injection_model_dir(self) -> Path:
        return self.models_dir / "injection-classifier"


class OllamaSettings(EngineSettings):
    """The Ollama connection every model call goes through; the host default uses loopback."""

    ollama_url: HttpUrl = HttpUrl("http://127.0.0.1:11434")


class IndexingSettings(OllamaSettings):
    """The Qdrant connection, the embedding model, collection and batch sizes.

    Host defaults use loopback ports.
    """

    qdrant_url: HttpUrl = HttpUrl("http://127.0.0.1:6333")
    qdrant_api_key: SecretStr
    qdrant_collection: str = "chunks"
    embedding_model: str = "qwen3-embedding:0.6b"
    embedding_dimensions: PositiveInt = 1024
    embed_batch_size: PositiveInt = 32
    upsert_batch_size: PositiveInt = 128


class RetrievalSettings(IndexingSettings):
    """How many hits each search returns, and how many merged chunks go on to post-retrieval."""

    retrieval_prefetch_limit: PositiveInt = 20
    retrieval_candidate_limit: PositiveInt = 30


class ChatSettings(OllamaSettings):
    """The chat model, its context window and timeout, and how much history a question sees."""

    llm_model: str = "qwen3.5:9b"
    # One context size for every chat call: Ollama reloads the model whenever it changes.
    llm_context_tokens: PositiveInt = 8192
    llm_timeout_seconds: PositiveFloat = 60
    query_history_turns: NonNegativeInt = 3
