"""Which errors an adapter raises for a failed call, chosen by the side of the pipeline it serves.

Ingestion reports failures as `DocumentProcessingError`s, so the worker can mark the version
failed or retry it; chat reports them as `RetrievalError`s, which are no document's fault.
"""

from dataclasses import dataclass

from doctrace.engine.documents import IndexingError, ServiceUnavailableError
from doctrace.engine.retrieval_errors import RetrievalError, RetrievalUnavailableError


@dataclass(frozen=True, slots=True)
class RaisedErrorTypes:
    """The exception types to raise when a service is unreachable or rejects a call."""

    unreachable: type[Exception]  # the service was never reached or never answered
    rejected: type[Exception]  # the service answered, refusing the call


INDEXING_FAILURES = RaisedErrorTypes(unreachable=ServiceUnavailableError, rejected=IndexingError)
RETRIEVAL_FAILURES = RaisedErrorTypes(
    unreachable=RetrievalUnavailableError, rejected=RetrievalError
)
