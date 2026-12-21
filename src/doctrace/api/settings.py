"""API settings: where the API's dependencies live and the secrets to reach them."""

from pathlib import Path

from pydantic import PositiveFloat, PositiveInt, SecretStr

from doctrace.core.settings import CoreSettings
from doctrace.engine.settings import IndexingSettings


class PostgresSettings(CoreSettings):
    """Connection settings for the app database; enough on their own for the migration job."""

    postgres_host: str = "127.0.0.1"
    postgres_port: int = 5432
    postgres_db: str = "app"
    postgres_user: str = "app"
    postgres_password: SecretStr


class ApiSettings(PostgresSettings, IndexingSettings):
    """Postgres and indexing settings plus the API's own; host defaults use loopback ports."""

    health_timeout_seconds: PositiveFloat = 2.0
    upload_dir: Path = Path("data/uploads")
    max_upload_bytes: PositiveInt = 50 * 1024 * 1024
