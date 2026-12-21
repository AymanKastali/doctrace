"""Alembic environment: runs the migrations online against the app database.

Callers that already hold a connection (the `migrate` command, the tests) pass it in
`config.attributes[CONNECTION_ATTRIBUTE]`; the Alembic CLI gets its own engine from the settings.
Logging is left to structlog, so there is no `logging.fileConfig` here.
"""

import asyncio
from typing import TYPE_CHECKING

from alembic import context

from doctrace_api.persistence.database import run_in_transaction
from doctrace_api.persistence.migrate import CONNECTION_ATTRIBUTE
from doctrace_api.persistence.models import Base
from doctrace_api.settings import PostgresSettings

if TYPE_CHECKING:
    from sqlalchemy import Connection


def _run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection, target_metadata=Base.metadata, compare_server_default=True
    )
    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    msg = "Offline mode is not supported: nothing generates SQL scripts; run against a database."
    raise RuntimeError(msg)

given_connection = context.config.attributes.get(CONNECTION_ATTRIBUTE)
if given_connection is None:
    asyncio.run(run_in_transaction(PostgresSettings(), _run_migrations))
else:
    _run_migrations(given_connection)
