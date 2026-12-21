"""Embeds chunk text with an Ollama embedding model, in batches, never truncating the input."""

from contextlib import contextmanager
from itertools import batched
from typing import TYPE_CHECKING

import httpx
import ollama

from doctrace.engine.documents import IndexingError, ServiceUnavailableError

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from doctrace.engine.ports.embedder import DenseVector
    from doctrace.engine.settings import IndexingSettings

# The client converts only HTTP status and connect errors; other transport failures
# (a dropped connection mid-request, a timeout) reach us as raw httpx errors.
UNREACHABLE_ERRORS = (ConnectionError, httpx.TransportError)
REJECTED_ERRORS = (ollama.ResponseError, ollama.RequestError)


@contextmanager
def open_ollama_embedder(settings: IndexingSettings) -> Generator[OllamaEmbedder]:
    """Yield an embedder on its own Ollama client; close the client on exit."""
    with ollama.Client(host=str(settings.ollama_url)) as client:
        yield OllamaEmbedder(client, settings.embedding_model, settings.embed_batch_size)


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
        except UNREACHABLE_ERRORS as error:
            raise ServiceUnavailableError(self._failure_message(error)) from error
        except REJECTED_ERRORS as error:
            raise IndexingError(self._failure_message(error)) from error
        returned_count = len(response.embeddings)
        if returned_count != len(batch):
            message = (
                f"embedding with {self._embedding_model} returned {returned_count} "
                f"vectors for {len(batch)} texts"
            )
            raise IndexingError(message)
        return [list(vector) for vector in response.embeddings]

    def _failure_message(self, error: Exception) -> str:
        # Only the error type: the server's message may quote the input text.
        return f"embedding with {self._embedding_model} failed: {type(error).__name__}"
