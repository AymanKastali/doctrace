import pytest
from docling_core.types.doc import DocItemLabel, DoclingDocument
from document_builder import TextSpec, build_document
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Tracer

from doctrace.engine.documents import NoTextLayerError, ParsedDocument
from doctrace.engine.ports.pdf_converter import PdfConversion
from doctrace.engine.stages.parsing.models import ParseInput
from doctrace.engine.stages.parsing.stage import ParsingStage


class FakePdfConverter:
    def __init__(self, conversion: PdfConversion) -> None:
        self._conversion = conversion

    def convert(self, pdf: bytes, filename: str) -> PdfConversion:  # noqa: ARG002
        return self._conversion


def _parse(
    tracer: Tracer, document: DoclingDocument, failed_pages: list[int] | None = None
) -> ParsedDocument:
    conversion = PdfConversion(
        document=document, page_count=len(document.pages), failed_pages=failed_pages or []
    )
    stage = ParsingStage(FakePdfConverter(conversion), tracer)
    return stage(ParseInput(pdf=b"%PDF", filename="report.pdf"))


def test_document_without_text_raises(tracer: Tracer) -> None:
    with pytest.raises(NoTextLayerError) as error:
        _parse(tracer, build_document([[]]))
    assert str(error.value) == "no text layer (scanned PDFs are not supported)"


def test_counts_and_failed_pages_carried(tracer: Tracer) -> None:
    document = build_document([[TextSpec("alpha"), TextSpec(" beta ")], [], [TextSpec("gamma")]])

    parsed = _parse(tracer, document, failed_pages=[2])

    assert parsed.page_coverage.failed_pages == [2]
    assert parsed.page_coverage.page_count == 3
    assert parsed.text_item_count == 3
    assert parsed.text_char_count == len("alpha") + len("beta") + len("gamma")
    assert parsed.page_coverage.pages_without_text == []


def test_text_less_page_of_mixed_document_listed(tracer: Tracer) -> None:
    document = build_document([[TextSpec("alpha")], [], [TextSpec("gamma")]])

    parsed = _parse(tracer, document)

    assert parsed.page_coverage.pages_without_text == [2]


def test_furniture_does_not_count_as_text(tracer: Tracer) -> None:
    document = build_document([[TextSpec("ACME", label=DocItemLabel.PAGE_HEADER, band="top")]])

    with pytest.raises(NoTextLayerError):
        _parse(tracer, document)


def test_emits_one_parse_span(tracer: Tracer, span_exporter: InMemorySpanExporter) -> None:
    document = build_document([[TextSpec("alpha")], [], [TextSpec("gamma")]])

    _parse(tracer, document, failed_pages=[3])

    [span] = span_exporter.get_finished_spans()
    assert span.name == "ingestion.parse"
    assert dict(span.attributes or {}) == {
        "doctrace.page_count": 3,
        "doctrace.failed_page_count": 1,
        "doctrace.pages_without_text_count": 1,
        "doctrace.text_item_count": 2,
    }
