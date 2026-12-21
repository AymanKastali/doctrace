"""The port indexing embeds chunks and retrieval embeds queries through; Ollama implements it."""

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence

# Module level, not under TYPE_CHECKING: the vector index's models validate against it at runtime.
type DenseVector = list[float]


class DenseEmbedder(Protocol):
    @property
    def embedding_model(self) -> str:
        """The embedding model, stored with each vector so no other model's vector is reused."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[DenseVector]:
        """One vector per text, in the same order; raises `IndexingError` when embedding fails."""
        ...

    def embed_queries(self, texts: Sequence[str]) -> list[DenseVector]:
        """One search vector per query, in the same order.

        Raises `RetrievalUnavailableError` when the model server is unreachable and
        `RetrievalError` when it rejects the request.
        """
        ...
