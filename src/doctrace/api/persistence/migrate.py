"""`python -m doctrace.api.persistence.migrate`: upgrade the app database to the newest revision.

The one migrator: the compose `migrate` service runs it before the API starts, and
`make migrate` on the host. At head it changes nothing and exits 0.
"""

import asyncio
from typing import TYPE_CHECKING

import structlog
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory

from doctrace.api.persistence.database import run_in_transaction
from doctrace.api.settings import PostgresSettings
from doctrace.core.logging_config import configure_logging

if TYPE_CHECKING:
    from sqlalchemy import Connection

# Also in the root pyproject.toml `[tool.alembic]` (the CLI); the image doesn't ship that file.
MIGRATIONS_LOCATION = "doctrace.api.persistence:migrations"
HEAD_REVISION = "head"
# The key env.py reads to reuse a caller's connection instead of opening its own.
CONNECTION_ATTRIBUTE = "connection"

logger = structlog.get_logger(__name__)


def main() -> None:
    """Load only the Postgres settings (least privilege), then upgrade to head."""
    settings = PostgresSettings()
    configure_logging(settings.log_level, settings.log_format)
    migration_scripts = ScriptDirectory.from_config(alembic_config())
    target_revision = migration_scripts.get_current_head()
    logger.info("migrations.started", target_revision=target_revision)
    asyncio.run(upgrade_to_head(settings))
    logger.info("migrations.finished", target_revision=target_revision)


def alembic_config() -> Config:
    """Alembic's configuration, built in code: the URL comes from the settings, not a file."""
    config = Config()
    config.set_main_option("script_location", MIGRATIONS_LOCATION)
    return config


async def upgrade_to_head(settings: PostgresSettings) -> None:
    """Apply every pending revision in one transaction."""
    await run_in_transaction(settings, _upgrade_on_connection)


def _upgrade_on_connection(connection: Connection) -> None:
    config = alembic_config()
    config.attributes[CONNECTION_ATTRIBUTE] = connection
    command.upgrade(config, HEAD_REVISION)


if __name__ == "__main__":
    main()
