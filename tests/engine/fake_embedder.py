"""A deterministic embedder for indexing and retrieval tests: each text maps to a fixed vector."""

import hashlib
from collections.abc import Sequence


class FakeEmbedder:
    def __init__(self, embedding_model: str = "fake-model", dimensions: int = 4) -> None:
        self._embedding_model = embedding_model
        self._dimensions = dimensions
        self.calls: list[list[str]] = []
        self.query_calls: list[list[str]] = []

    @property
    def embedding_model(self) -> str:
        return self._embedding_model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._vector(text) for text in texts]

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        self.query_calls.append(list(texts))
        return [self.query_vector(text) for text in texts]

    def query_vector(self, text: str) -> list[float]:
        return self._vector(f"query:{text}")

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(f"{self._embedding_model}:{text}".encode()).digest()
        return [digest[position % len(digest)] / 255 for position in range(self._dimensions)]
