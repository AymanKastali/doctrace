"""Builds retrieved chunks and per-query hit lists for retrieval tests."""

from uuid import UUID, uuid5

from doctrace.engine.ports.search_index import QueryHits, RetrievedChunk, ScoredHit

VERSION_ID = UUID("00000000-0000-0000-0000-0000000000a1")
DOCUMENT_ID = UUID("00000000-0000-0000-0000-0000000000d1")


def chunk(index: int) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid5(VERSION_ID, str(index)),
        version_id=VERSION_ID,
        document_id=DOCUMENT_ID,
        filename="FILENAME-SENTINEL.pdf",
        chunk_index=index,
        text=f"CHUNK-SENTINEL {index}",
        section_path=["Intro"],
        page_start=1,
        page_end=1,
    )


def query_hits(query: str, fused: list[tuple[int, float]]) -> QueryHits:
    """Hits whose fused list holds the (chunk index, score) pairs; dense and BM25 mirror it."""
    chunks = [chunk(index) for index, _ in fused]
    scored = [ScoredHit(chunk_id=chunk(index).chunk_id, score=score) for index, score in fused]
    return QueryHits(
        query=query,
        dense=scored,
        bm25=scored,
        fused=scored,
        chunks={retrieved.chunk_id: retrieved for retrieved in chunks},
    )
