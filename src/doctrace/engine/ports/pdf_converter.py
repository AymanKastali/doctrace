"""The port parsing converts PDFs through; the Docling adapter implements it."""

from typing import Protocol

from docling_core.types.doc import DoclingDocument

from doctrace.engine.frozen_model import FrozenModel


class PdfConversion(FrozenModel):
    """A converted PDF; `failed_pages` lists pages the converter could not parse."""

    document: DoclingDocument
    page_count: int
    failed_pages: list[int]


class PdfConverter(Protocol):
    def convert(self, pdf: bytes, filename: str) -> PdfConversion:
        """Convert the PDF; raises `PdfConversionError` when the document cannot be used."""
        ...
