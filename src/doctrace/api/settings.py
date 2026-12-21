"""API settings: where the API's dependencies live and the secrets to reach them."""

from pathlib import Path

from pydantic import HttpUrl, PositiveFloat, SecretStr
from pydantic_settings import SettingsConfigDict

from doctrace.core.settings import CoreSettings

CONTAINER_SECRETS_DIR = Path("/run/secrets")


class PostgresSettings(CoreSettings):
    """Connection settings for the app database; enough on their own for the migration job."""

    model_config = SettingsConfigDict(
        # Host runs and tests have no such dir; pydantic-settings would warn, pytest would fail.
        secrets_dir=CONTAINER_SECRETS_DIR if CONTAINER_SECRETS_DIR.is_dir() else None,
    )

    postgres_host: str = "127.0.0.1"
    postgres_port: int = 5432
    postgres_db: str = "app"
    postgres_user: str = "app"
    postgres_password: SecretStr


class ApiSettings(PostgresSettings):
    """Connection settings for Ollama, Qdrant and Postgres; host defaults use loopback ports."""

    ollama_url: HttpUrl = HttpUrl("http://127.0.0.1:11434")
    qdrant_url: HttpUrl = HttpUrl("http://127.0.0.1:6333")
    qdrant_api_key: SecretStr
    health_timeout_seconds: PositiveFloat = 2.0
