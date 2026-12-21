"""Engine settings: where the offline models live, and how documents are parsed and chunked."""

from pathlib import Path

from pydantic import PositiveFloat, PositiveInt

from doctrace_core.settings import CoreSettings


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
