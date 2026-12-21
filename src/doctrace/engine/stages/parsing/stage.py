"""Parsing stage: PDF bytes → `ParsedDocument`, refusing PDFs without a text layer."""

from collections import Counter
from typing import TYPE_CHECKING

import structlog
from docling_core.types.doc import TextItem

from doctrace.engine.documents import NoTextLayerError, PageCoverage, ParsedDocument

if TYPE_CHECKING:
    from docling_core.types.doc import DoclingDocument
    from opentelemetry.trace import Tracer

    from doctrace.engine.ports.pdf_converter import PdfConversion, PdfConverter
    from doctrace.engine.stages.parsing.models import ParseInput

logger = structlog.get_logger(__name__)


class ParsingStage:
    def __init__(self, converter: PdfConverter, tracer: Tracer) -> None:
        self._converter = converter
        self._tracer = tracer

    def __call__(self, parse_input: ParseInput) -> ParsedDocument:
        with self._tracer.start_as_current_span("ingestion.parse") as span:
            conversion = self._converter.convert(parse_input.pdf, parse_input.filename)
            parsed = _to_parsed_document(conversion)
            span.set_attributes(
                {
                    "doctrace.page_count": parsed.page_coverage.page_count,
                    "doctrace.failed_page_count": len(parsed.page_coverage.failed_pages),
                    "doctrace.pages_without_text_count": len(
                        parsed.page_coverage.pages_without_text
                    ),
                    "doctrace.text_item_count": parsed.text_item_count,
                }
            )
            _log_result(parsed, parse_input.filename)
            if not parsed.has_text_layer:
                raise NoTextLayerError
            return parsed


def _to_parsed_document(conversion: PdfConversion) -> ParsedDocument:
    text_items = _body_text_items(conversion.document)
    body_text_char_count = sum(len(item.text.strip()) for item in text_items)
    return ParsedDocument(
        document=conversion.document,
        page_coverage=_page_coverage(conversion, text_items),
        text_item_count=len(text_items),
        text_char_count=body_text_char_count,
    )


def _body_text_items(document: DoclingDocument) -> list[TextItem]:
    """Text items of the body layer (the default of `iterate_items`) that hold any text."""
    return [
        item
        for item, _level in document.iterate_items()
        if isinstance(item, TextItem) and item.text.strip()
    ]


def _page_coverage(conversion: PdfConversion, text_items: list[TextItem]) -> PageCoverage:
    text_items_per_page = Counter(prov.page_no for item in text_items for prov in item.prov)
    parsed_pages = (
        page_no
        for page_no in range(1, conversion.page_count + 1)
        if page_no not in conversion.failed_pages
    )
    pages_without_text = [page_no for page_no in parsed_pages if not text_items_per_page[page_no]]
    return PageCoverage(
        page_count=conversion.page_count,
        failed_pages=conversion.failed_pages,
        pages_without_text=pages_without_text,
    )


def _log_result(parsed: ParsedDocument, filename: str) -> None:
    pages_without_text = parsed.page_coverage.pages_without_text
    if pages_without_text:
        logger.warning("pages_without_text", filename=filename, pages=pages_without_text)
    logger.info(
        "document_parsed",
        filename=filename,
        page_count=parsed.page_coverage.page_count,
        failed_pages=parsed.page_coverage.failed_pages,
        text_item_count=parsed.text_item_count,
        text_char_count=parsed.text_char_count,
    )
