from docling_core.types.doc import DoclingDocument, TableCell, TableData
from docling_core.types.doc.document import ContentLayer
from document_builder import TextSpec, build_document
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Tracer

from doctrace_engine.documents import (
    MovedFurniture,
    NormalizedDocument,
    PageCoverage,
    ParsedDocument,
)
from doctrace_engine.stages.normalization.stage import NormalizationStage

HEADER = TextSpec("ACME Report", band="top")


def _parsed(
    document: DoclingDocument, pages_without_text: list[int] | None = None
) -> ParsedDocument:
    return ParsedDocument(
        document=document,
        page_coverage=PageCoverage(
            page_count=len(document.pages),
            failed_pages=[],
            pages_without_text=pages_without_text or [],
        ),
        text_item_count=0,
        text_char_count=1,
    )


def _normalize(tracer: Tracer, parsed: ParsedDocument) -> NormalizedDocument:
    return NormalizationStage(tracer)(parsed)


def test_orig_and_provenance_untouched(tracer: Tracer) -> None:
    raw = "ﬁnal  report"
    document = build_document([[TextSpec(raw)]])

    normalized = _normalize(tracer, _parsed(document))

    [item] = normalized.document.texts
    assert item.text == "final report"
    assert item.orig == raw
    assert item.prov[0].charspan == (0, len(raw))


def test_input_not_mutated(tracer: Tracer) -> None:
    document = build_document([[HEADER, TextSpec("ﬁne")]] * 3)
    parsed = _parsed(document)
    before = parsed.document.model_dump()

    _normalize(tracer, parsed)

    assert parsed.document.model_dump() == before


def test_report_counts(tracer: Tracer) -> None:
    document = build_document([[HEADER, TextSpec("ﬁne"), TextSpec("clean")]] * 3)

    report = _normalize(tracer, _parsed(document)).report

    assert report.changed_item_count == 3
    assert report.furniture == [
        MovedFurniture(masked_text="acme report", pages=[1, 2, 3], reason="repeating")
    ]


def test_furniture_moved_not_deleted(tracer: Tracer) -> None:
    document = build_document([[HEADER, TextSpec("body")]] * 3)

    normalized = _normalize(tracer, _parsed(document))

    headers = [item for item in normalized.document.texts if item.text == "ACME Report"]
    assert len(headers) == 3
    assert {item.content_layer for item in headers} == {ContentLayer.FURNITURE}


def test_share_ignores_text_less_pages(tracer: Tracer) -> None:
    document = build_document([[HEADER]] * 3 + [[TextSpec("body")], [], []])

    report = _normalize(tracer, _parsed(document, pages_without_text=[5, 6])).report

    assert [furniture.pages for furniture in report.furniture] == [[1, 2, 3]]


def test_table_cells_cleaned(tracer: Tracer) -> None:
    document = build_document([[TextSpec("body")]])
    cell = TableCell(
        text="net­  income",
        start_row_offset_idx=0,
        end_row_offset_idx=1,
        start_col_offset_idx=0,
        end_col_offset_idx=1,
    )
    document.add_table(TableData(table_cells=[cell], num_rows=1, num_cols=1))

    normalized = _normalize(tracer, _parsed(document))

    assert normalized.document.tables[0].data.table_cells[0].text == "net income"
    assert normalized.report.changed_item_count == 1


def test_emits_one_normalize_span(tracer: Tracer, span_exporter: InMemorySpanExporter) -> None:
    document = build_document([[HEADER, TextSpec("ﬁne")]] * 3)

    _normalize(tracer, _parsed(document))

    [span] = span_exporter.get_finished_spans()
    assert span.name == "ingestion.normalize"
    assert dict(span.attributes or {}) == {
        "doctrace.changed_item_count": 3,
        "doctrace.moved_furniture_count": 1,
    }
