from collections.abc import Iterator

from fastapi import FastAPI, UploadFile
from fastapi.testclient import TestClient

from doctrace.api.ingestion.body_limit import MULTIPART_OVERHEAD_BYTES, BodyLimitMiddleware

LIMIT = 1_000
OVER_BODY_LIMIT = LIMIT + MULTIPART_OVERHEAD_BYTES + 1


def _client() -> tuple[TestClient, list[int]]:
    received_sizes: list[int] = []
    app = FastAPI()

    @app.post("/documents")
    async def upload(file: UploadFile) -> dict[str, int]:
        content = await file.read()
        received_sizes.append(len(content))
        return {"size": len(content)}

    @app.post("/other")
    async def other(file: UploadFile) -> dict[str, int]:
        return {"size": len(await file.read())}

    app.add_middleware(BodyLimitMiddleware, path="/documents", max_upload_bytes=LIMIT)
    return TestClient(app), received_sizes


def test_content_length_over_limit_is_413_without_reading() -> None:
    client, received_sizes = _client()

    response = client.post("/documents", files={"file": ("a.pdf", b"x" * OVER_BODY_LIMIT)})

    assert response.status_code == 413
    assert response.json() == {"detail": f"upload exceeds {LIMIT} bytes"}
    assert received_sizes == []


def test_body_over_limit_without_content_length_is_413() -> None:
    client, received_sizes = _client()
    boundary = "b0undary"
    head = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.pdf"\r\n'
        "Content-Type: application/pdf\r\n\r\n"
    ).encode()

    def chunked_body() -> Iterator[bytes]:
        yield head
        for _ in range(OVER_BODY_LIMIT // 1_000 + 1):
            yield b"x" * 1_000
        yield f"\r\n--{boundary}--\r\n".encode()

    response = client.post(
        "/documents",
        content=chunked_body(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )

    assert response.status_code == 413
    assert received_sizes == []


def test_body_within_limit_passes() -> None:
    client, received_sizes = _client()

    response = client.post("/documents", files={"file": ("a.pdf", b"x" * 100)})

    assert response.status_code == 200
    assert received_sizes == [100]


def test_other_paths_and_methods_are_not_limited() -> None:
    client, _ = _client()

    other_path = client.post("/other", files={"file": ("a.pdf", b"x" * OVER_BODY_LIMIT)})
    other_method = client.get("/documents")

    assert other_path.status_code == 200
    assert other_method.status_code == 405
