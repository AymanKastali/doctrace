"""Settings shared by every doctrace app, read from `DOCTRACE_*` environment variables."""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

type LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
type LogFormat = Literal["console", "json"]
type TraceExporter = Literal["console", "none"]

CONTAINER_SECRETS_DIR = Path("/run/secrets")


class CoreSettings(BaseSettings):
    """Logging and tracing settings; each app subclasses it for its own variables."""

    model_config = SettingsConfigDict(
        env_prefix="DOCTRACE_",
        env_file=".env",
        extra="ignore",
        frozen=True,
        # Host runs and tests have no such dir; pydantic-settings would warn, pytest would fail.
        secrets_dir=CONTAINER_SECRETS_DIR if CONTAINER_SECRETS_DIR.is_dir() else None,
    )

    log_level: LogLevel = "INFO"
    log_format: LogFormat = "console"
    trace_exporter: TraceExporter = "console"
