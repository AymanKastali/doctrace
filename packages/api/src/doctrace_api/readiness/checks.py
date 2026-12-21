"""Dependency checks: an HTTP endpoint answering 2xx, and Postgres answering a query.

Failure reasons name only an HTTP status or an exception type: error messages from
the drivers can contain connection details, credentials included.
"""

from typing import TYPE_CHECKING

import httpx2
import psycopg

from doctrace_api.readiness.probe import DependencyUnavailableError

if TYPE_CHECKING:
    from doctrace_api.settings import ApiSettings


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
    """Passes when a fresh connection to the app database answers `SELECT 1`."""

    name = "postgres"

    def __init__(self, settings: ApiSettings) -> None:
        self._settings = settings

    async def check(self) -> None:
        try:
            async with await psycopg.AsyncConnection.connect(
                host=self._settings.postgres_host,
                port=self._settings.postgres_port,
                dbname=self._settings.postgres_db,
                user=self._settings.postgres_user,
                password=self._settings.postgres_password.get_secret_value(),
            ) as connection:
                await connection.execute("SELECT 1")
        except psycopg.Error as error:
            raise DependencyUnavailableError(type(error).__name__) from error
