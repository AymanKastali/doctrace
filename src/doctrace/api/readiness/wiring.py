"""Builds the real dependency checks from the settings, with the HTTP clients they share."""

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import httpx2

from doctrace.api.readiness.checks import HttpEndpointCheck, PostgresCheck

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from sqlalchemy.ext.asyncio import AsyncEngine

    from doctrace.api.readiness.probe import DependencyCheck
    from doctrace.api.settings import ApiSettings

OLLAMA_VERSION_PATH = "/api/version"
# An authenticated endpoint, so a wrong API key shows as HTTP 401 (/readyz skips auth).
QDRANT_COLLECTIONS_PATH = "/collections"


@asynccontextmanager
async def open_dependency_checks(
    settings: ApiSettings, engine: AsyncEngine
) -> AsyncGenerator[list[DependencyCheck]]:
    """Yield the Ollama, Qdrant and Postgres checks; close their HTTP clients on exit."""
    qdrant_auth_header = {"api-key": settings.qdrant_api_key.get_secret_value()}
    async with (
        httpx2.AsyncClient(base_url=str(settings.ollama_url)) as ollama_client,
        httpx2.AsyncClient(
            base_url=str(settings.qdrant_url), headers=qdrant_auth_header
        ) as qdrant_client,
    ):
        yield [
            HttpEndpointCheck("ollama", ollama_client, OLLAMA_VERSION_PATH),
            HttpEndpointCheck("qdrant", qdrant_client, QDRANT_COLLECTIONS_PATH),
            PostgresCheck(engine),
        ]
