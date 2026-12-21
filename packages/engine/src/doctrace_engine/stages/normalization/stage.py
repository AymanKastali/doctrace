"""Normalization stage: cleans text and moves leftover page furniture out of the body.

Works on a deep copy; Docling's original text stays in each item's `orig`.
"""

from typing import TYPE_CHECKING

import structlog
from docling_core.types.doc import ContentLayer, TableItem, TextItem

from doctrace_engine.documents import NormalizationReport, NormalizedDocument
from doctrace_engine.stages.normalization.furniture import find_furniture
from doctrace_engine.stages.normalization.text import clean_text

if TYPE_CHECKING:
    from docling_core.types.doc import DoclingDocument, TableCell
    from opentelemetry.trace import Tracer

    from doctrace_engine.documents import ParsedDocument
    from doctrace_engine.stages.normalization.furniture import FurnitureFinding

logger = structlog.get_logger(__name__)


class NormalizationStage:
    def __init__(self, tracer: Tracer) -> None:
        self._tracer = tracer

    def __call__(self, parsed: ParsedDocument) -> NormalizedDocument:
        with self._tracer.start_as_current_span("ingestion.normalize") as span:
            document = parsed.document.model_copy(deep=True)
            changed_item_count = _count_items_needing_cleaning(parsed.document)
            _clean_items(document)
            findings = find_furniture(document, parsed.page_coverage.text_page_count)
            _move_to_furniture_layer(findings)
            furniture = [finding.furniture for finding in findings]
            report = NormalizationReport(changed_item_count=changed_item_count, furniture=furniture)
            span.set_attributes(
                {
                    "doctrace.changed_item_count": report.changed_item_count,
                    "doctrace.moved_furniture_count": len(report.furniture),
                }
            )
            logger.info(
                "document_normalized",
                changed_item_count=report.changed_item_count,
                moved_furniture_count=len(report.furniture),
            )
            return NormalizedDocument(
                document=document, page_coverage=parsed.page_coverage, report=report
            )


def _count_items_needing_cleaning(document: DoclingDocument) -> int:
    """Body text items and tables whose text `clean_text` would change."""
    return sum(1 for item in _cleanable_items(document) if _needs_cleaning(item))


def _clean_items(document: DoclingDocument) -> None:
    """Clean every body text item and table cell in place."""
    for item in _cleanable_items(document):
        for text_holder in _text_holders(item):
            text_holder.text = clean_text(text_holder.text)


def _cleanable_items(document: DoclingDocument) -> list[TextItem | TableItem]:
    return [
        item for item, _level in document.iterate_items() if isinstance(item, (TextItem, TableItem))
    ]


def _needs_cleaning(item: TextItem | TableItem) -> bool:
    return any(clean_text(holder.text) != holder.text for holder in _text_holders(item))


def _text_holders(item: TextItem | TableItem) -> list[TextItem] | list[TableCell]:
    """What holds the item's text: the item itself, or a table's cells."""
    if isinstance(item, TableItem):
        return item.data.table_cells
    return [item]


def _move_to_furniture_layer(findings: list[FurnitureFinding]) -> None:
    """Move furniture items to the furniture layer: kept, not deleted."""
    for finding in findings:
        for item in finding.items:
            item.content_layer = ContentLayer.FURNITURE
