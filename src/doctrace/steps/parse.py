"""Parse: PDF bytes → a Docling document that keeps headings, tables and page numbers. No OCR."""

from io import BytesIO
from typing import TYPE_CHECKING

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.io import DocumentStream

if TYPE_CHECKING:
    from pathlib import Path

    from docling_core.types.doc.document import DoclingDocument


class NoTextLayerError(ValueError):
    """The PDF has no extractable text, so it is scanned: OCR is out of scope."""


def create_pdf_converter(models_dir: Path) -> DocumentConverter:
    """Loads Docling's layout and table models from disk; slow, so build it once."""
    pipeline_options = PdfPipelineOptions(
        artifacts_path=models_dir, do_ocr=False, do_table_structure=True
    )
    return DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)},
    )


def parse_pdf(converter: DocumentConverter, pdf: bytes, filename: str) -> DoclingDocument:
    source = DocumentStream(name=filename, stream=BytesIO(pdf))
    document = converter.convert(source).document
    has_text_layer = any(item.text.strip() for item in document.texts)
    if not has_text_layer:
        message = f"{filename} has no text layer (scanned PDFs are not supported)"
        raise NoTextLayerError(message)
    return document
