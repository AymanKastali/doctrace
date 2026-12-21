"""Throwaway databases on the compose Postgres: the `app` database is never touched."""

import uuid
from collections.abc import Generator, Iterator
from contextlib import contextmanager

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import URL, Connection, Engine, create_engine, text

from doctrace_api.persistence import migrate
from doctrace_api.persistence.database import database_url
from doctrace_api.settings import PostgresSettings

MAINTENANCE_DATABASE = "postgres"


@pytest.fixture
def alembic_config() -> Config:
    return migrate.alembic_config()


@contextmanager
def throwaway_database() -> Generator[URL]:
    """Create `doctrace_test_<hex>` and drop it afterwards, even with open connections."""
    app_url = database_url(PostgresSettings())
    name = f"doctrace_test_{uuid.uuid4().hex}"
    admin = create_engine(app_url.set(database=MAINTENANCE_DATABASE), isolation_level="AUTOCOMMIT")
    with admin.connect() as connection:
        connection.execute(text(f'CREATE DATABASE "{name}"'))
    try:
        yield app_url.set(database=name)
    finally:
        with admin.connect() as connection:
            connection.execute(text(f'DROP DATABASE "{name}" WITH (FORCE)'))
        admin.dispose()


def upgrade(config: Config, engine: Engine, revision: str = "head") -> None:
    with engine.begin() as connection:
        config.attributes[migrate.CONNECTION_ATTRIBUTE] = connection
        command.upgrade(config, revision)


@pytest.fixture(scope="session")
def migrated_engine() -> Iterator[Engine]:
    with throwaway_database() as url:
        engine = create_engine(url)
        upgrade(migrate.alembic_config(), engine)
        yield engine
        engine.dispose()


@pytest.fixture
def migrated_connection(migrated_engine: Engine) -> Iterator[Connection]:
    """A connection to the migrated database; everything it writes is rolled back."""
    with migrated_engine.connect() as connection:
        transaction = connection.begin()
        yield connection
        transaction.rollback()
