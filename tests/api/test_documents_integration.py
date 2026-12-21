"""Uploads through the real app: a throwaway database, its own Qdrant collection, real models.

Needs `make up` (Postgres, Qdrant, Ollama) and `make models`.
"""

import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models
from sqlalchemy import Engine

from doctrace.api.app import create_app
from doctrace.api.settings import ApiSettings

pytestmark = [
    pytest.mark.integration,
    pytest.mark.models,
    pytest.mark.filterwarnings("ignore:Api key is used with an insecure connection"),
    # Docling's own pipeline reads its deprecated `generate_table_images` option.
    pytest.mark.filterwarnings("ignore:This field is deprecated:DeprecationWarning"),
]

FIXTURES = Path(__file__).parents[1] / "engine" / "fixtures"
REPOSITORY_ROOT = Path(__file__).parents[2]
TERMINAL_STATUSES = {"indexed", "failed"}
POLL_TIMEOUT_SECONDS = 120
POLL_INTERVAL_SECONDS = 0.5


@pytest.fixture
def settings(migrated_engine: Engine, tmp_path: Path) -> ApiSettings:
    throwaway_database = migrated_engine.url.database
    assert throwaway_database is not None
    return ApiSettings(
        postgres_db=throwaway_database,
        qdrant_collection=f"test_{uuid.uuid4().hex}",
        upload_dir=tmp_path / "uploads",
        models_dir=REPOSITORY_ROOT / "models",
    )


@pytest.fixture
def qdrant(settings: ApiSettings) -> Iterator[QdrantClient]:
    client = QdrantClient(
        url=str(settings.qdrant_url), api_key=settings.qdrant_api_key.get_secret_value()
    )
    yield client
    client.delete_collection(settings.qdrant_collection)
    client.close()


@pytest.fixture
def client(settings: ApiSettings, qdrant: QdrantClient) -> Iterator[TestClient]:  # noqa: ARG001 - deletes the collection afterwards
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def _unique_pdf(fixture_name: str) -> bytes:
    """The fixture with a trailing PDF comment, so each test's file has its own hash."""
    return (FIXTURES / fixture_name).read_bytes() + f"\n% {uuid.uuid4()}\n".encode()


def _upload(client: TestClient, filename: str, content: bytes) -> Any:  # noqa: ANN401 - JSON
    response = client.post("/documents", files={"file": (filename, content, "application/pdf")})
    assert response.status_code in {200, 202}, response.text
    return response


def _wait_for_version(client: TestClient, document_id: str, version_id: str) -> dict[str, Any]:
    deadline = time.monotonic() + POLL_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        detail = client.get(f"/documents/{document_id}").json()
        (version,) = [v for v in detail["versions"] if v["id"] == version_id]
        if version["status"] in TERMINAL_STATUSES:
            return version
        time.sleep(POLL_INTERVAL_SECONDS)
    pytest.fail(f"version {version_id} did not finish in {POLL_TIMEOUT_SECONDS}s")


def _ingest(client: TestClient, filename: str, content: bytes) -> tuple[str, dict[str, Any]]:
    body = _upload(client, filename, content).json()
    document_id = body["document"]["id"]
    return document_id, _wait_for_version(client, document_id, body["version"]["id"])


def _points_of(qdrant: QdrantClient, settings: ApiSettings, field: str, value: str) -> int:
    condition = models.FieldCondition(key=field, match=models.MatchValue(value=value))
    return qdrant.count(
        settings.qdrant_collection, count_filter=models.Filter(must=[condition]), exact=True
    ).count


def test_upload_indexes_text_pdf(
    client: TestClient, qdrant: QdrantClient, settings: ApiSettings
) -> None:
    upload = _upload(client, "text.pdf", _unique_pdf("text.pdf"))

    assert upload.status_code == 202
    assert upload.headers["location"].endswith(f"/documents/{upload.json()['document']['id']}")
    version = _wait_for_version(
        client, upload.json()["document"]["id"], upload.json()["version"]["id"]
    )
    assert version["status"] == "indexed", version["failure_reason"]
    assert version["page_count"] == 3
    assert version["chunk_count"] > 0
    assert set(version["stage_durations_ms"]) == {"parse", "normalize", "chunk", "embed", "upsert"}
    assert _points_of(qdrant, settings, "version_id", version["id"]) == version["chunk_count"]


def test_reupload_same_file_is_duplicate(client: TestClient) -> None:
    content = _unique_pdf("text.pdf")
    first = _upload(client, "text.pdf", content).json()

    second = _upload(client, "renamed.pdf", content)

    assert second.status_code == 200
    assert second.json()["duplicate"] is True
    assert second.json()["version"]["id"] == first["version"]["id"]


def test_changed_file_same_name_supersedes_and_reuses(
    client: TestClient, qdrant: QdrantClient, settings: ApiSettings
) -> None:
    content = _unique_pdf("text.pdf")
    document_id, v1 = _ingest(client, "report.pdf", content)

    _, v2 = _ingest(client, "report.pdf", content + b"% v2\n")

    detail = client.get(f"/documents/{document_id}").json()
    statuses = {version["id"]: version["status"] for version in detail["versions"]}
    assert statuses == {v2["id"]: "indexed", v1["id"]: "superseded"}
    assert v2["chunks_embedded"] == 0 < v2["chunk_count"]
    assert v2["chunks_deleted"] == v1["chunk_count"]
    assert _points_of(qdrant, settings, "version_id", v1["id"]) == 0


def test_scanned_pdf_fails_with_message(client: TestClient) -> None:
    _, version = _ingest(client, "scanned.pdf", _unique_pdf("scanned.pdf"))

    assert version["status"] == "failed"
    assert version["failure_reason"] == "no text layer (scanned PDFs are not supported)"


def test_delete_removes_rows_and_points(
    client: TestClient, qdrant: QdrantClient, settings: ApiSettings
) -> None:
    document_id, version = _ingest(client, "text.pdf", _unique_pdf("text.pdf"))
    assert version["status"] == "indexed"

    response = client.delete(f"/documents/{document_id}")

    assert response.status_code == 204
    assert client.get(f"/documents/{document_id}").status_code == 404
    assert _points_of(qdrant, settings, "document_id", document_id) == 0


def test_not_a_pdf_is_415(client: TestClient) -> None:
    response = client.post(
        "/documents", files={"file": ("notes.pdf", b"plain text", "application/pdf")}
    )

    assert response.status_code == 415
