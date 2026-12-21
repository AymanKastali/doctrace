"""What the stages hand to each other: the document at each step, and why processing failed.

Error messages never contain document text.
"""

from typing import Literal
from uuid import UUID

from docling_core.types.doc import DoclingDocument

from doctrace.engine.frozen_model import FrozenModel


class DocumentProcessingError(Exception):
    """A document cannot be processed; the message says why, without its content."""


class NoTextLayerError(DocumentProcessingError):
    """The PDF has no extractable text, e.g. a scan (OCR is out of scope)."""

    def __init__(self) -> None:
        super().__init__("no text layer (scanned PDFs are not supported)")


class PdfConversionError(DocumentProcessingError):
    """The PDF could not be converted: corrupt, encrypted, or timed out."""


class ChunkWithoutPageError(DocumentProcessingError):
    """A chunk has no page provenance, so it could not be cited."""

    def __init__(self) -> None:
        super().__init__("chunk has no page provenance, so it cannot be cited")


class IndexingError(DocumentProcessingError):
    """Chunks could not be embedded or stored; the message names the failing step."""


class ServiceUnavailableError(IndexingError):
    """Ollama or Qdrant could not be reached; retrying later may succeed."""


class PageCoverage(FrozenModel):
    """Which of the document's pages hold usable body text."""

    page_count: int
    failed_pages: list[int]
    pages_without_text: list[int]

    @property
    def text_page_count(self) -> int:
        """Pages that were parsed and hold body text."""
        pages_without_usable_text = len(self.failed_pages) + len(self.pages_without_text)
        return self.page_count - pages_without_usable_text


class ParsedDocument(FrozenModel):
    """The converted document and what parsing found about its text, body layer only."""

    document: DoclingDocument
    page_coverage: PageCoverage
    text_item_count: int
    text_char_count: int

    @property
    def has_text_layer(self) -> bool:
        return self.text_char_count > 0


type FurnitureReason = Literal["repeating", "page_number"]


class MovedFurniture(FrozenModel):
    """A line normalization moved out of the body."""

    masked_text: str  # lower-cased, digits masked as `#`
    pages: list[int]
    reason: FurnitureReason


class NormalizationReport(FrozenModel):
    changed_item_count: int
    furniture: list[MovedFurniture]


class NormalizedDocument(FrozenModel):
    """The cleaned document; `report` shows what normalization changed."""

    document: DoclingDocument
    page_coverage: PageCoverage
    report: NormalizationReport


class Chunk(FrozenModel):
    """A citable piece of a document: `text` is shown, `embedding_text` is embedded."""

    document_id: UUID
    filename: str
    chunk_index: int
    text: str
    embedding_text: str
    section_path: list[str]
    page_start: int
    page_end: int
    token_count: int
    # SHA-256 of `embedding_text` only, so an unchanged chunk keeps its hash across versions.
    content_hash: str


class ChunkedDocument(FrozenModel):
    """The chunks in reading order; `oversized_chunk_count` counts those over `max_tokens`."""

    chunks: list[Chunk]
    max_tokens: int
    oversized_chunk_count: int
