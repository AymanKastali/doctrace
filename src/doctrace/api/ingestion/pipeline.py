"""Runs one document version through the engine: parse → normalize → chunk → index.

The engine is assembled on the first run, not at startup: loading the Docling models takes
seconds, and the API must answer health checks long before the first upload arrives.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from doctrace.api.ingestion.jobs import IngestionOutcome
from doctrace.core.timing import timed
from doctrace.engine.adapters.docling.converter import DoclingPdfConverter
from doctrace.engine.adapters.docling.tokenizer import load_embedding_tokenizer
from doctrace.engine.stages.chunking.models import ChunkInput
from doctrace.engine.stages.chunking.stage import ChunkingStage
from doctrace.engine.stages.indexing.models import IndexInput
from doctrace.engine.stages.indexing.stage import IndexingStage
from doctrace.engine.stages.normalization.stage import NormalizationStage
from doctrace.engine.stages.parsing.models import ParseInput
from doctrace.engine.stages.parsing.stage import ParsingStage

if TYPE_CHECKING:
    from collections.abc import Callable

    from opentelemetry.trace import Tracer

    from doctrace.api.ingestion.jobs import IngestionJob
    from doctrace.api.settings import ApiSettings
    from doctrace.engine.documents import (
        ChunkedDocument,
        NormalizedDocument,
        ParsedDocument,
    )
    from doctrace.engine.ports.embedder import DenseEmbedder
    from doctrace.engine.ports.vector_index import VectorIndex
    from doctrace.engine.stages.indexing.models import IndexResult


@dataclass(frozen=True)
class IngestionStages:
    """The four engine stages one version passes through, in order."""

    parse: Callable[[ParseInput], ParsedDocument]
    normalize: Callable[[ParsedDocument], NormalizedDocument]
    chunk: Callable[[ChunkInput], ChunkedDocument]
    index: Callable[[IndexInput], IndexResult]


def build_stages(
    settings: ApiSettings, vector_index: VectorIndex, embedder: DenseEmbedder, tracer: Tracer
) -> IngestionStages:
    """The real stages: Docling with its offline models, the embedding tokenizer, the index."""
    return IngestionStages(
        parse=ParsingStage(DoclingPdfConverter(settings), tracer),
        normalize=NormalizationStage(tracer),
        chunk=ChunkingStage(load_embedding_tokenizer(settings), tracer),
        index=IndexingStage(embedder, vector_index, settings.embedding_dimensions, tracer),
    )


class IngestionPipeline:
    """Runs versions through stages built on the first run; synchronous, so run it off the loop."""

    def __init__(self, build: Callable[[], IngestionStages]) -> None:
        self._build = build
        self._stages: IngestionStages | None = None

    def run(self, job: IngestionJob, pdf: bytes) -> IngestionOutcome:
        stages = self._built_stages()
        parse_input = ParseInput(pdf=pdf, filename=job.filename)
        parsed, parse_ms = timed(lambda: stages.parse(parse_input))
        normalized, normalize_ms = timed(lambda: stages.normalize(parsed))
        chunk_input = ChunkInput(
            document_id=job.document_id, filename=job.filename, normalized=normalized
        )
        chunked, chunk_ms = timed(lambda: stages.chunk(chunk_input))
        index_input = IndexInput(
            version_id=job.version_id, previous_version_id=job.previous_version_id, chunked=chunked
        )
        indexed = stages.index(index_input)
        return IngestionOutcome(
            page_count=parsed.page_coverage.page_count,
            chunk_count=len(chunked.chunks),
            chunks_embedded=indexed.embedded_count,
            stage_durations_ms={
                "parse": parse_ms,
                "normalize": normalize_ms,
                "chunk": chunk_ms,
                "embed": indexed.embed_ms,
                "upsert": indexed.upsert_ms,
            },
        )

    def _built_stages(self) -> IngestionStages:
        if self._stages is None:
            self._stages = self._build()
        return self._stages
