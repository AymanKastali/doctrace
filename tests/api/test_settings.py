from pathlib import Path

import pytest
from pydantic import ValidationError

from doctrace.api.settings import ApiSettings, PostgresSettings

SETTINGS_VARIABLES = (
    "DOCTRACE_OLLAMA_URL",
    "DOCTRACE_QDRANT_URL",
    "DOCTRACE_QDRANT_API_KEY",
    "DOCTRACE_POSTGRES_HOST",
    "DOCTRACE_POSTGRES_PORT",
    "DOCTRACE_POSTGRES_DB",
    "DOCTRACE_POSTGRES_USER",
    "DOCTRACE_POSTGRES_PASSWORD",
    "DOCTRACE_HEALTH_TIMEOUT_SECONDS",
    "DOCTRACE_UPLOAD_DIR",
    "DOCTRACE_MAX_UPLOAD_BYTES",
)


@pytest.fixture(autouse=True)
def _clear_doctrace_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in SETTINGS_VARIABLES:
        monkeypatch.delenv(variable, raising=False)


def test_defaults_point_at_loopback() -> None:
    settings = ApiSettings(_env_file=None, qdrant_api_key="key", postgres_password="pw")
    assert str(settings.ollama_url) == "http://127.0.0.1:11434/"
    assert str(settings.qdrant_url) == "http://127.0.0.1:6333/"
    assert settings.postgres_host == "127.0.0.1"
    assert (settings.postgres_port, settings.postgres_db, settings.postgres_user) == (
        5432,
        "app",
        "app",
    )
    assert settings.health_timeout_seconds == 2.0


def test_secrets_are_required() -> None:
    with pytest.raises(ValidationError) as error:
        ApiSettings(_env_file=None)
    message = str(error.value)
    assert "qdrant_api_key" in message
    assert "postgres_password" in message


def test_secrets_read_from_secrets_dir(tmp_path: Path) -> None:
    (tmp_path / "doctrace_postgres_password").write_text("pg-from-file")
    (tmp_path / "doctrace_qdrant_api_key").write_text("key-from-file")

    settings = ApiSettings(_env_file=None, _secrets_dir=tmp_path)

    assert settings.postgres_password.get_secret_value() == "pg-from-file"
    assert settings.qdrant_api_key.get_secret_value() == "key-from-file"


def test_secrets_never_render() -> None:
    settings = ApiSettings(_env_file=None, qdrant_api_key="hunter2", postgres_password="hunter2")
    assert "hunter2" not in repr(settings)
    assert "hunter2" not in str(settings.model_dump())


def test_postgres_settings_load_without_qdrant_key() -> None:
    settings = PostgresSettings(_env_file=None, postgres_password="pw")
    assert not hasattr(settings, "qdrant_api_key")


def test_upload_defaults() -> None:
    settings = ApiSettings(_env_file=None, qdrant_api_key="k", postgres_password="p")
    assert settings.upload_dir == Path("data/uploads")
    assert settings.max_upload_bytes == 52_428_800
