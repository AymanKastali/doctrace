"""Why chat-side retrieval failed; messages never contain a query or chunk text.

Separate from `DocumentProcessingError`: a failed search is a chat failure, not a document failure.
"""


class RetrievalError(Exception):
    """Queries could not be embedded or searched; the message names the failing step."""


class RetrievalUnavailableError(RetrievalError):
    """Ollama or Qdrant could not be reached; retrying later may succeed."""
