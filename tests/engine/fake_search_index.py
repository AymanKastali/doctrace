"""A search index for retrieval tests: returns canned hits and records what it was asked."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from uuid import UUID

from doctrace.engine.ports.search_index import QueryHits, SearchQuery


@dataclass
class FakeSearchIndex:
    hits: list[QueryHits] = field(default_factory=list)
    error: Exception | None = None
    calls: list[tuple[list[SearchQuery], list[UUID], int]] = field(default_factory=list)

    def search(
        self, queries: Sequence[SearchQuery], version_ids: Collection[UUID], limit: int
    ) -> list[QueryHits]:
        self.calls.append((list(queries), list(version_ids), limit))
        if self.error is not None:
            raise self.error
        return self.hits
