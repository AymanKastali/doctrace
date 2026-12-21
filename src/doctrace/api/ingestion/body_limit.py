"""Caps the size of upload request bodies before the form parser spools them to disk.

Starlette spools uploaded files without any size limit, so the cap has to hold while the body
is still arriving: a declared `Content-Length` over the cap is refused unread, and a body
that grows past it (chunked, or a lying header) is cut off with the same `413`.
"""

import json
from contextlib import suppress
from http import HTTPStatus
from typing import TYPE_CHECKING

from doctrace.api.ingestion.uploads import UploadTooLargeError

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Message, Receive, Scope, Send

# Room for the multipart boundaries and part headers around the file itself.
MULTIPART_OVERHEAD_BYTES = 65_536


class BodyLimitMiddleware:
    """Answers `413` when a `POST` to `path` carries more than an upload of `max_upload_bytes`."""

    def __init__(self, app: ASGIApp, path: str, max_upload_bytes: int) -> None:
        self._app = app
        self._path = path
        self._max_body_bytes = max_upload_bytes + MULTIPART_OVERHEAD_BYTES
        detail = str(UploadTooLargeError(max_upload_bytes))
        self._too_large_body = json.dumps({"detail": detail}).encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not self._applies_to(scope):
            await self._app(scope, receive, send)
            return
        declared_length = _declared_content_length(scope)
        declares_oversized_body = (
            declared_length is not None and declared_length > self._max_body_bytes
        )
        if declares_oversized_body:
            await _send_too_large(send, self._too_large_body)
            return
        guard = _BodyGuard(self._max_body_bytes, receive, send)
        # Plain Starlette lets the error reach us; FastAPI turns it into a 400 the guard drops.
        with suppress(_BodyTooLargeError):
            await self._app(scope, guard.receive, guard.send)
        if guard.limit_exceeded:
            await _send_too_large(send, self._too_large_body)

    def _applies_to(self, scope: Scope) -> bool:
        is_http_request = scope["type"] == "http"
        if not is_http_request:
            return False
        is_post = scope["method"] == "POST"
        is_upload_path = scope["path"] == self._path
        return is_post and is_upload_path


def _declared_content_length(scope: Scope) -> int | None:
    for name, value in scope["headers"]:
        if name == b"content-length" and value.isdigit():
            return int(value)
    return None


class _BodyTooLargeError(Exception):
    """Raised from `receive` once the body passes the cap."""


class _BodyGuard:
    """Counts body bytes as the app reads them; past the cap, the app's response is dropped."""

    def __init__(self, max_body_bytes: int, receive: Receive, send: Send) -> None:
        self._max_body_bytes = max_body_bytes
        self._receive = receive
        self._send = send
        self._received_bytes = 0
        self.limit_exceeded = False

    async def receive(self) -> Message:
        message = await self._receive()
        if message["type"] == "http.request":
            self._received_bytes += len(message.get("body", b""))
            if self._received_bytes > self._max_body_bytes:
                self.limit_exceeded = True
                raise _BodyTooLargeError
        return message

    async def send(self, message: Message) -> None:
        if not self.limit_exceeded:
            await self._send(message)


async def _send_too_large(send: Send, body: bytes) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})
