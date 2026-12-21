import pytest
from alembic.script import ScriptDirectory
from sqlalchemy.exc import OperationalError

from doctrace_api.persistence.migrate import MIGRATIONS_LOCATION, alembic_config, upgrade_to_head
from doctrace_api.settings import PostgresSettings

pytestmark = pytest.mark.anyio


async def test_config_finds_the_initial_revision() -> None:
    config = alembic_config()

    assert config.get_main_option("script_location") == MIGRATIONS_LOCATION
    assert ScriptDirectory.from_config(config).get_current_head() is not None


async def test_migrate_fails_without_database_and_hides_password(
    caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = PostgresSettings(_env_file=None, postgres_port=1, postgres_password="s3cret-value")

    with pytest.raises(OperationalError) as error:
        await upgrade_to_head(settings)

    captured = capsys.readouterr()
    for output in (caplog.text, captured.out, captured.err, str(error.value)):
        assert "s3cret-value" not in output
