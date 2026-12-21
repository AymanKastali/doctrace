"""Engine settings: offline models, parsing and chunking limits, and where chunks are indexed."""

from pathlib import Path

from pydantic import HttpUrl, PositiveFloat, PositiveInt, SecretStr

from doctrace.core.settings import CoreSettings


class EngineSettings(CoreSettings):
    """Model locations and pipeline limits, read from `DOCTRACE_*` environment variables."""

    models_dir: Path = Path("models")
    tokenizer_repo: str = "Qwen/Qwen3-Embedding-0.6B"
    tokenizer_revision: str = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    chunk_max_tokens: PositiveInt = 512
    parse_timeout_seconds: PositiveFloat = 300
    parse_threads: PositiveInt = 4

    @property
    def docling_models_dir(self) -> Path:
        return self.models_dir / "docling"

    @property
    def tokenizer_dir(self) -> Path:
        return self.models_dir / "tokenizer"


class IndexingSettings(EngineSettings):
    """Ollama and Qdrant connections, the embedding model, collection and batch sizes.

    Host defaults use loopback ports.
    """

    ollama_url: HttpUrl = HttpUrl("http://127.0.0.1:11434")
    qdrant_url: HttpUrl = HttpUrl("http://127.0.0.1:6333")
    qdrant_api_key: SecretStr
    qdrant_collection: str = "chunks"
    embedding_model: str = "qwen3-embedding:0.6b"
    embedding_dimensions: PositiveInt = 1024
    embed_batch_size: PositiveInt = 32
    upsert_batch_size: PositiveInt = 128
