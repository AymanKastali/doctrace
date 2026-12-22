"""Configuration, read from `DOCTRACE_*` environment variables or the local `.env` file."""

from pathlib import Path

from pydantic import HttpUrl
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCTRACE_", env_file=".env", extra="ignore")

    ollama_url: HttpUrl = HttpUrl("http://127.0.0.1:11434")
    qdrant_url: HttpUrl = HttpUrl("http://127.0.0.1:6333")
    qdrant_collection: str = "pdf_chunks"
    llm_model: str = "qwen3.5:9b"
    embedding_model: str = "qwen3-embedding:0.6b"
    models_dir: Path = Path("models")

    @property
    def docling_models_dir(self) -> Path:
        return self.models_dir / "docling"

    @property
    def tokenizer_dir(self) -> Path:
        return self.models_dir / "tokenizer"

    @property
    def injection_classifier_dir(self) -> Path:
        return self.models_dir / "injection-classifier"

    @property
    def reranker_dir(self) -> Path:
        return self.models_dir / "reranker"
