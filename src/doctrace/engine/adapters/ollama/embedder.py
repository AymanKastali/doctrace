"""Embeds chunk text with an Ollama embedding model, in batches, never truncating the input."""

from itertools import batched
from typing import TYPE_CHECKING

import httpx
import ollama

from doctrace.engine.documents import IndexingError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from doctrace.engine.ports.embedder import DenseVector

# The client converts only HTTP status and connect errors; other transport failures
# (a dropped connection mid-request, a timeout) reach us as raw httpx errors.
OLLAMA_ERRORS = (ollama.ResponseError, ollama.RequestError, ConnectionError, httpx.TransportError)


class OllamaEmbedder:
    """Implements `DenseEmbedder`; documents get no instruction prefix (that is for queries)."""

    def __init__(self, client: ollama.Client, embedding_model: str, batch_size: int) -> None:
        self._client = client
        self._embedding_model = embedding_model
        self._batch_size = batch_size

    @property
    def embedding_model(self) -> str:
        return self._embedding_model

    def embed_documents(self, texts: Sequence[str]) -> list[DenseVector]:
        vectors: list[DenseVector] = []
        for batch in batched(texts, self._batch_size, strict=False):
            vectors.extend(self._embed_batch(batch))
        return vectors

    def _embed_batch(self, batch: tuple[str, ...]) -> list[DenseVector]:
        try:
            # truncate=False: an input over the model's context fails instead of being cut silently.
            response = self._client.embed(model=self._embedding_model, input=batch, truncate=False)
        except OLLAMA_ERRORS as error:
            # Only the error type: the server's message may quote the input text.
            message = f"embedding with {self._embedding_model} failed: {type(error).__name__}"
            raise IndexingError(message) from error
        returned_count = len(response.embeddings)
        if returned_count != len(batch):
            message = (
                f"embedding with {self._embedding_model} returned {returned_count} "
                f"vectors for {len(batch)} texts"
            )
            raise IndexingError(message)
        return [list(vector) for vector in response.embeddings]
