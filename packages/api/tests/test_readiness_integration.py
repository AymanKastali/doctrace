import pytest
from fastapi.testclient import TestClient

from doctrace_api.app import create_app
from doctrace_api.settings import ApiSettings


@pytest.mark.integration
def test_ready_on_the_running_stack() -> None:
    with TestClient(create_app(ApiSettings())) as client:
        response = client.get("/health/ready")

    assert response.status_code == 200
    dependencies = response.json()["dependencies"]
    assert {name: d["status"] for name, d in dependencies.items()} == {
        "ollama": "ok",
        "qdrant": "ok",
        "postgres": "ok",
    }
