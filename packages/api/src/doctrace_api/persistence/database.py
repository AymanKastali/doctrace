"""The app database's URL and the async engine that connects to it."""

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
from sqlalchemy import URL
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable

    from opentelemetry.trace import TracerProvider
    from sqlalchemy import Connection

    from doctrace_api.settings import PostgresSettings

DRIVER_NAME = "postgresql+psycopg"
CONNECT_TIMEOUT_SECONDS = 5


def database_url(settings: PostgresSettings) -> URL:
    """Build the URL from parts, so special characters need no escaping and it renders masked."""
    return URL.create(
        DRIVER_NAME,
        username=settings.postgres_user,
        password=settings.postgres_password.get_secret_value(),
        host=settings.postgres_host,
        port=settings.postgres_port,
        database=settings.postgres_db,
    )


def create_database_engine(settings: PostgresSettings) -> AsyncEngine:
    """Create a pooled engine that drops dead connections and fails fast when unreachable."""
    return create_async_engine(
        database_url(settings),
        pool_pre_ping=True,
        connect_args={"connect_timeout": CONNECT_TIMEOUT_SECONDS},
    )


@asynccontextmanager
async def open_database_engine(
    settings: PostgresSettings, tracer_provider: TracerProvider
) -> AsyncGenerator[AsyncEngine]:
    """Yield the process's engine, tracing every SQL statement; untrace and dispose on exit.

    The instrumentor is a process-wide singleton that skips an engine while it is active,
    so it must be removed on exit for the next engine (a test, a reload) to be traced.
    """
    engine = create_database_engine(settings)
    instrumentor = SQLAlchemyInstrumentor()
    instrumentor.instrument(engine=engine.sync_engine, tracer_provider=tracer_provider)
    try:
        yield engine
    finally:
        instrumentor.uninstrument()
        await engine.dispose()


async def run_in_transaction(
    settings: PostgresSettings, work: Callable[[Connection], None]
) -> None:
    """Run synchronous `work` in one transaction on a short-lived engine, then dispose it."""
    engine = create_database_engine(settings)
    try:
        async with engine.begin() as connection:
            await connection.run_sync(work)
    finally:
        await engine.dispose()
