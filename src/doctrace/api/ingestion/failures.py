"""Turns an ingestion error into the reason a user reads next to the failed version."""

from doctrace.engine.documents import DocumentProcessingError


class IngestionFailedError(Exception):
    """A version can't be ingested, for a reason outside the engine; the message is for the user."""


def failure_reason(error: BaseException, trace_id: str) -> str:
    """The error's own message when it is a known failure; else a pointer to the trace.

    Unexpected errors may carry internals, so their message stays in the logs and the trace.
    """
    is_known_failure = isinstance(error, (DocumentProcessingError, IngestionFailedError))
    if is_known_failure:
        return str(error)
    return f"unexpected error (trace {trace_id})"
