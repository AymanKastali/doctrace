"""Embed: text → dense vectors from the local embedding model (Qwen3-Embedding via Ollama)."""

from itertools import batched
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import ollama

# Qwen3-Embedding's model card: queries carry an instruction, passages are embedded as they are.
QUERY_TEMPLATE = (
    "Instruct: Given a question, retrieve passages from a document that answer it\nQuery: {query}"
)
PASSAGES_PER_CALL = 32

type Vector = list[float]


class Embedder:
    def __init__(self, client: ollama.Client, model_name: str) -> None:
        self._client = client
        self._model_name = model_name

    def embed_passages(self, passages: list[str]) -> list[Vector]:
        vectors: list[Vector] = []
        for batch in batched(passages, PASSAGES_PER_CALL, strict=False):
            vectors.extend(self._embed(list(batch)))
        return vectors

    def embed_queries(self, queries: list[str]) -> list[Vector]:
        return self._embed([QUERY_TEMPLATE.format(query=query) for query in queries])

    def _embed(self, texts: list[str]) -> list[Vector]:
        # truncate=False: text over the model's context fails loudly instead of being cut.
        response = self._client.embed(model=self._model_name, input=texts, truncate=False)
        return [list(vector) for vector in response.embeddings]
