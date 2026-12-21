import httpx2
import pytest

from doctrace_api.persistence.database import create_database_engine
from doctrace_api.readiness.checks import HttpEndpointCheck, PostgresCheck
from doctrace_api.readiness.probe import DependencyUnavailableError
from doctrace_api.settings import ApiSettings

pytestmark = pytest.mark.anyio

BASE_URL = "http://dependency.test"


def _client(handler: httpx2.MockTransport) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(base_url=BASE_URL, transport=handler)


async def test_http_check_ok() -> None:
    seen_paths: list[str] = []

    def answer_ok(request: httpx2.Request) -> httpx2.Response:
        seen_paths.append(request.url.path)
        return httpx2.Response(200)

    async with _client(httpx2.MockTransport(answer_ok)) as client:
        await HttpEndpointCheck("ollama", client, "/api/version").check()

    assert seen_paths == ["/api/version"]


async def test_http_check_reports_status() -> None:
    transport = httpx2.MockTransport(lambda _request: httpx2.Response(401))
    async with _client(transport) as client:
        with pytest.raises(DependencyUnavailableError) as error:
            await HttpEndpointCheck("qdrant", client, "/collections").check()

    assert error.value.reason == "HTTP 401"


async def test_http_check_reports_transport_error() -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        msg = "refused"
        raise httpx2.ConnectError(msg, request=request)

    async with _client(httpx2.MockTransport(refuse)) as client:
        with pytest.raises(DependencyUnavailableError) as error:
            await HttpEndpointCheck("qdrant", client, "/collections").check()

    assert error.value.reason == "ConnectError"


async def test_postgres_check_unreachable_hides_credentials() -> None:
    settings = ApiSettings(
        _env_file=None,
        postgres_port=1,
        postgres_password="s3cret-value",
        qdrant_api_key="key",
    )

    engine = create_database_engine(settings)

    try:
        with pytest.raises(DependencyUnavailableError) as error:
            await PostgresCheck(engine).check()
    finally:
        await engine.dispose()

    assert error.value.reason == "OperationalError"
    assert "s3cret-value" not in str(error.value)
