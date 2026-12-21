"""Dependency checks: an HTTP endpoint answering 2xx, and the database answering a query.

Failure reasons name only an HTTP status or an exception type: error messages from
the drivers can contain connection details, credentials included.
"""

from typing import TYPE_CHECKING

import httpx2
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from doctrace_api.readiness.probe import DependencyUnavailableError

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncEngine


class HttpEndpointCheck:
    """Passes when `GET path` on the client's base URL answers with a 2xx status."""

    def __init__(self, name: str, client: httpx2.AsyncClient, path: str) -> None:
        self.name = name
        self._client = client
        self._path = path

    async def check(self) -> None:
        try:
            response = await self._client.get(self._path)
        except httpx2.TransportError as error:
            raise DependencyUnavailableError(type(error).__name__) from error
        if not response.is_success:
            msg = f"HTTP {response.status_code}"
            raise DependencyUnavailableError(msg)


class PostgresCheck:
    """Passes when a connection from the app's engine answers `SELECT 1`."""

    name = "postgres"

    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def check(self) -> None:
        try:
            async with self._engine.connect() as connection:
                await connection.execute(text("SELECT 1"))
        except SQLAlchemyError as error:
            raise DependencyUnavailableError(type(error).__name__) from error
