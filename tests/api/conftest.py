import pytest

from .persistence.conftest import migrated_engine  # noqa: F401 - a fixture, shared with the end-to-end tests


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"
