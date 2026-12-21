"""Chunking stage: a normalized document → token-sized chunks that know their pages and section.

Chunks over the token limit are kept and reported, never truncated: the limit is a retrieval
quality target, and the embedding model accepts far longer input.
"""

import hashlib
import warnings
from dataclasses import dataclass
from statistics import fmean
from typing import TYPE_CHECKING

import structlog
from docling_core.transforms.chunker.hierarchical_chunker import DocChunk
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker

from doctrace_engine.documents import Chunk, ChunkedDocument, ChunkWithoutPageError

if TYPE_CHECKING:
    from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer
    from opentelemetry.trace import Tracer

    from doctrace_engine.stages.chunking.models import ChunkInput

# HybridChunker warns with the chunk's text when a heading path alone exceeds the limit, then
# drops the headings and carries on; the text must not reach the logs.
HEADINGS_DROPPED_WARNING = "Headers and captions for this chunk are longer"

logger = structlog.get_logger(__name__)


class ChunkingStage:
    def __init__(self, tokenizer: BaseTokenizer, tracer: Tracer) -> None:
        self._tokenizer = tokenizer
        self._chunker = HybridChunker(tokenizer=tokenizer, merge_peers=True)
        self._tracer = tracer

    def __call__(self, chunk_input: ChunkInput) -> ChunkedDocument:
        with self._tracer.start_as_current_span("ingestion.chunk") as span:
            chunks = self._build_chunks(chunk_input)
            max_tokens = self._tokenizer.get_max_tokens()
            statistics = _TokenStatistics.from_chunks(chunks, max_tokens)
            span.set_attributes(
                {
                    "doctrace.chunk_count": len(chunks),
                    "doctrace.max_chunk_tokens": statistics.max_chunk_tokens,
                    "doctrace.mean_chunk_tokens": statistics.mean_chunk_tokens,
                    "doctrace.oversized_chunk_count": len(statistics.oversized_chunks),
                }
            )
            _log_result(chunk_input, chunks, statistics.oversized_chunks)
            return ChunkedDocument(
                chunks=chunks,
                max_tokens=max_tokens,
                oversized_chunk_count=len(statistics.oversized_chunks),
            )

    def _build_chunks(self, chunk_input: ChunkInput) -> list[Chunk]:
        """Chunks in reading order, empty ones dropped, indexed contiguously from 0."""
        non_empty_doc_chunks = [
            doc_chunk for doc_chunk in self._doc_chunks(chunk_input) if doc_chunk.text.strip()
        ]
        return [
            self._to_chunk(chunk_input, chunk_index, doc_chunk)
            for chunk_index, doc_chunk in enumerate(non_empty_doc_chunks)
        ]

    def _doc_chunks(self, chunk_input: ChunkInput) -> list[DocChunk]:
        # shortcut: catch_warnings swaps the process-wide filters, so it is not thread-safe;
        # upgrade if stages ever run in parallel threads.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=HEADINGS_DROPPED_WARNING)
            base_chunks = list(self._chunker.chunk(chunk_input.normalized.document))
        # HybridChunker yields DocChunks typed as BaseChunk; validating an instance returns it.
        return [DocChunk.model_validate(base_chunk) for base_chunk in base_chunks]

    def _to_chunk(self, chunk_input: ChunkInput, chunk_index: int, doc_chunk: DocChunk) -> Chunk:
        embedding_text = self._chunker.contextualize(doc_chunk)
        page_numbers = _page_numbers(doc_chunk)
        page_start, page_end = min(page_numbers), max(page_numbers)
        section_path = doc_chunk.meta.headings or []
        token_count = self._tokenizer.count_tokens(embedding_text)
        content_hash = hashlib.sha256(embedding_text.encode()).hexdigest()
        return Chunk(
            document_id=chunk_input.document_id,
            filename=chunk_input.filename,
            chunk_index=chunk_index,
            text=doc_chunk.text,
            embedding_text=embedding_text,
            section_path=section_path,
            page_start=page_start,
            page_end=page_end,
            token_count=token_count,
            content_hash=content_hash,
        )


def _page_numbers(doc_chunk: DocChunk) -> list[int]:
    page_numbers = [prov.page_no for item in doc_chunk.meta.doc_items for prov in item.prov]
    if not page_numbers:
        raise ChunkWithoutPageError
    return page_numbers


def _log_result(
    chunk_input: ChunkInput, chunks: list[Chunk], oversized_chunks: list[Chunk]
) -> None:
    for chunk in oversized_chunks:
        logger.warning(
            "oversized_chunk", chunk_index=chunk.chunk_index, token_count=chunk.token_count
        )
    logger.info(
        "document_chunked",
        document_id=str(chunk_input.document_id),
        filename=chunk_input.filename,
        chunk_count=len(chunks),
        oversized_chunk_count=len(oversized_chunks),
    )


@dataclass(frozen=True)
class _TokenStatistics:
    max_chunk_tokens: int
    mean_chunk_tokens: float
    oversized_chunks: list[Chunk]

    @classmethod
    def from_chunks(cls, chunks: list[Chunk], max_tokens: int) -> _TokenStatistics:
        token_counts = [chunk.token_count for chunk in chunks]
        mean_chunk_tokens = fmean(token_counts) if token_counts else 0.0
        oversized_chunks = [chunk for chunk in chunks if chunk.token_count > max_tokens]
        return cls(
            max_chunk_tokens=max(token_counts, default=0),
            mean_chunk_tokens=mean_chunk_tokens,
            oversized_chunks=oversized_chunks,
        )
