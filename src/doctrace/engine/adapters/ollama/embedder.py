"""Embeds chunk text and search queries with an Ollama embedding model, never truncating input."""

from contextlib import contextmanager
from itertools import batched
from typing import TYPE_CHECKING

import ollama

from doctrace.engine.adapters.failure_errors import INDEXING_FAILURES, RETRIEVAL_FAILURES
from doctrace.engine.adapters.ollama.client_errors import REJECTED_ERRORS, UNREACHABLE_ERRORS

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from doctrace.engine.adapters.failure_errors import RaisedErrorTypes
    from doctrace.engine.ports.embedder import DenseVector
    from doctrace.engine.settings import IndexingSettings

# Qwen3-Embedding's query format; documents are embedded without it, as its model card says.
QUERY_TEMPLATE = "Instruct: {instruction}\nQuery: {query}"
QUERY_INSTRUCTION = "Given a question, retrieve passages from a document that answer it"


@contextmanager
def open_ollama_embedder(settings: IndexingSettings) -> Generator[OllamaEmbedder]:
    """Yield an embedder on its own Ollama client; close the client on exit."""
    with ollama.Client(host=str(settings.ollama_url)) as client:
        yield OllamaEmbedder(client, settings.embedding_model, settings.embed_batch_size)


class OllamaEmbedder:
    """Implements `DenseEmbedder`; only queries get Qwen3-Embedding's instruction prefix."""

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
            vectors.extend(self._embed(batch, INDEXING_FAILURES))
        return vectors

    def embed_queries(self, texts: Sequence[str]) -> list[DenseVector]:
        # One call, not batched: a question brings at most a handful of queries.
        instructed_queries = [
            QUERY_TEMPLATE.format(instruction=QUERY_INSTRUCTION, query=text) for text in texts
        ]
        return self._embed(instructed_queries, RETRIEVAL_FAILURES)

    def _embed(self, texts: Sequence[str], failures: RaisedErrorTypes) -> list[DenseVector]:
        try:
            # truncate=False: an input over the model's context fails instead of being cut silently.
            response = self._client.embed(model=self._embedding_model, input=texts, truncate=False)
        except UNREACHABLE_ERRORS as error:
            raise failures.unreachable(self._failure_message(error)) from error
        except REJECTED_ERRORS as error:
            raise failures.rejected(self._failure_message(error)) from error
        returned_count = len(response.embeddings)
        if returned_count != len(texts):
            message = (
                f"embedding with {self._embedding_model} returned {returned_count} "
                f"vectors for {len(texts)} texts"
            )
            raise failures.rejected(message)
        return [list(vector) for vector in response.embeddings]

    def _failure_message(self, error: Exception) -> str:
        # Only the error type: the server's message may quote the input text.
        return f"embedding with {self._embedding_model} failed: {type(error).__name__}"
