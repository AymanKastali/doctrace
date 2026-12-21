from typing import Any

import pytest
from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
from opentelemetry.sdk.trace import TracerProvider

from doctrace.api.persistence import database
from doctrace.api.persistence.database import (
    create_database_engine,
    database_url,
    open_database_engine,
)
from doctrace.api.settings import PostgresSettings

PASSWORD = "p@ss/w:rd%"


@pytest.fixture
def settings() -> PostgresSettings:
    return PostgresSettings(
        _env_file=None,
        postgres_host="db",
        postgres_port=6543,
        postgres_db="app",
        postgres_user="app",
        postgres_password=PASSWORD,
    )


def test_url_carries_connection_fields(settings: PostgresSettings) -> None:
    url = database_url(settings)
    assert url.drivername == "postgresql+psycopg"
    assert (url.host, url.port, url.database, url.username) == ("db", 6543, "app", "app")
    assert url.password == PASSWORD


def test_url_never_renders_password(settings: PostgresSettings) -> None:
    url = database_url(settings)
    assert PASSWORD not in str(url)
    assert PASSWORD not in repr(url)


def test_engine_pings_and_times_out(
    settings: PostgresSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded: dict[str, Any] = {}

    def record_engine_arguments(url: object, **options: object) -> str:
        recorded["url"] = url
        recorded.update(options)
        return "engine"

    monkeypatch.setattr(database, "create_async_engine", record_engine_arguments)

    assert create_database_engine(settings) == "engine"
    assert recorded == {
        "url": database_url(settings),
        "pool_pre_ping": True,
        "connect_args": {"connect_timeout": 5},
    }


@pytest.mark.anyio
async def test_lifespan_disposes_engine(settings: PostgresSettings) -> None:
    async with open_database_engine(settings, TracerProvider()) as engine:
        pool_in_use = engine.pool
        assert SQLAlchemyInstrumentor().is_instrumented_by_opentelemetry

    assert engine.pool is not pool_in_use  # dispose() closes the pool and starts a new one
    assert not SQLAlchemyInstrumentor().is_instrumented_by_opentelemetry
    async with open_database_engine(settings, TracerProvider()):
        assert SQLAlchemyInstrumentor().is_instrumented_by_opentelemetry
