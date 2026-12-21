import uuid

import pytest
from docling_core.types.doc import ContentLayer, DocItemLabel, DoclingDocument
from document_builder import TextSpec, build_document
from fake_tokenizer import FakeTokenizer, NonSplittingTokenizer
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Tracer

from doctrace_engine.documents import (
    ChunkedDocument,
    ChunkWithoutPageError,
    NormalizationReport,
    NormalizedDocument,
    PageCoverage,
)
from doctrace_engine.stages.chunking.models import ChunkInput
from doctrace_engine.stages.chunking.stage import ChunkingStage

DOCUMENT_ID = uuid.UUID("00000000-0000-0000-0000-000000000001")


def _heading(text: str, level: int = 1) -> TextSpec:
    return TextSpec(text, label=DocItemLabel.SECTION_HEADER, level=level)


def _words(count: int, word: str = "word") -> str:
    return " ".join(f"{word}{index}" for index in range(count))


def _chunk(
    tracer: Tracer,
    document: DoclingDocument,
    tokenizer: FakeTokenizer | None = None,
    document_id: uuid.UUID = DOCUMENT_ID,
) -> ChunkedDocument:
    normalized = NormalizedDocument(
        document=document,
        page_coverage=PageCoverage(
            page_count=len(document.pages), failed_pages=[], pages_without_text=[]
        ),
        report=NormalizationReport(changed_item_count=0, furniture=[]),
    )
    stage = ChunkingStage(tokenizer or FakeTokenizer(), tracer)
    return stage(ChunkInput(document_id=document_id, filename="report.pdf", normalized=normalized))


def test_chunk_pages_span_its_items(tracer: Tracer) -> None:
    document = build_document([[_heading("Intro"), TextSpec("first part")], [TextSpec("second")]])

    [chunk] = _chunk(tracer, document).chunks

    assert (chunk.page_start, chunk.page_end) == (1, 2)


def test_section_path_from_headings(tracer: Tracer) -> None:
    document = build_document(
        [[_heading("Intro"), _heading("Scope", level=2), TextSpec("the paragraph")]]
    )

    [chunk] = _chunk(tracer, document).chunks

    assert chunk.section_path == ["Intro", "Scope"]
    assert chunk.embedding_text.startswith("Intro")
    assert "the paragraph" in chunk.embedding_text
    assert "Intro" not in chunk.text


def test_indexes_contiguous_and_metadata_carried(tracer: Tracer) -> None:
    document = build_document(
        [
            [_heading("One"), TextSpec("first paragraph")],
            [_heading("Two"), TextSpec("   ")],
            [_heading("Three"), TextSpec("third paragraph")],
        ]
    )

    chunks = _chunk(tracer, document).chunks

    assert all(chunk.text.strip() for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert {(chunk.document_id, chunk.filename) for chunk in chunks} == {
        (DOCUMENT_ID, "report.pdf")
    }


def test_long_paragraph_split_within_limit(tracer: Tracer) -> None:
    document = build_document([[TextSpec(_words(100))]])

    chunked = _chunk(tracer, document)

    assert len(chunked.chunks) > 1
    assert all(chunk.token_count <= 20 for chunk in chunked.chunks)
    assert chunked.oversized_chunk_count == 0
    assert chunked.max_tokens == 20


def test_overflowing_heading_path_does_not_raise(tracer: Tracer) -> None:
    document = build_document([[_heading(_words(25, "h")), TextSpec("short body")]])

    [chunk] = _chunk(tracer, document).chunks

    assert chunk.text == "short body"
    assert chunk.section_path == []


# docling-core reads its own deprecated `meta.captions` on this fallback path.
@pytest.mark.filterwarnings("ignore:deprecated:DeprecationWarning:docling_core")
def test_oversized_chunk_is_kept_and_counted(tracer: Tracer) -> None:
    document = build_document([[TextSpec(_words(30))]])

    chunked = _chunk(tracer, document, tokenizer=NonSplittingTokenizer())

    oversized = [chunk for chunk in chunked.chunks if chunk.token_count > chunked.max_tokens]
    assert oversized
    assert chunked.oversized_chunk_count == len(oversized)
    assert " ".join(chunk.text for chunk in chunked.chunks) == _words(30)


def test_furniture_never_in_chunks(tracer: Tracer) -> None:
    document = build_document([[TextSpec("ACME Report", band="top"), TextSpec("body text")]])
    document.texts[0].content_layer = ContentLayer.FURNITURE

    chunks = _chunk(tracer, document).chunks

    assert all("ACME" not in chunk.embedding_text for chunk in chunks)


def test_hash_depends_on_embedding_text_only(tracer: Tracer) -> None:
    pages = [[_heading("One"), TextSpec("alpha beta")], [_heading("Two"), TextSpec("gamma")]]
    other_id = uuid.UUID("00000000-0000-0000-0000-000000000002")

    original = _chunk(tracer, build_document(pages)).chunks
    same_text_other_id = _chunk(tracer, build_document(pages), document_id=other_id).chunks
    edited_pages = [pages[0], [_heading("Two"), TextSpec("delta")]]
    edited = _chunk(tracer, build_document(edited_pages)).chunks

    original_hashes = [chunk.content_hash for chunk in original]
    assert [chunk.content_hash for chunk in same_text_other_id] == original_hashes
    edited_hashes = [chunk.content_hash for chunk in edited]
    assert edited_hashes[0] == original_hashes[0]
    assert edited_hashes[1] != original_hashes[1]


def test_missing_provenance_raises(tracer: Tracer) -> None:
    document = build_document([[TextSpec("no page")]])
    document.texts[0].prov = []

    with pytest.raises(ChunkWithoutPageError):
        _chunk(tracer, document)


def test_document_with_only_furniture_yields_no_chunks(tracer: Tracer) -> None:
    document = build_document([[TextSpec("Slide title", band="top")]] * 3)
    for item in document.texts:
        item.content_layer = ContentLayer.FURNITURE

    assert _chunk(tracer, document).chunks == []


def test_emits_one_chunk_span(tracer: Tracer, span_exporter: InMemorySpanExporter) -> None:
    document = build_document([[TextSpec(_words(30))]])

    chunks = _chunk(tracer, document).chunks

    [span] = span_exporter.get_finished_spans()
    token_counts = [chunk.token_count for chunk in chunks]
    assert span.name == "ingestion.chunk"
    assert dict(span.attributes or {}) == {
        "doctrace.chunk_count": len(chunks),
        "doctrace.max_chunk_tokens": max(token_counts),
        "doctrace.mean_chunk_tokens": sum(token_counts) / len(token_counts),
        "doctrace.oversized_chunk_count": 0,
    }


def test_span_of_empty_document_reports_zero_mean(
    tracer: Tracer, span_exporter: InMemorySpanExporter
) -> None:
    document = build_document([[TextSpec("furniture", band="top")]])
    document.texts[0].content_layer = ContentLayer.FURNITURE

    _chunk(tracer, document)

    [span] = span_exporter.get_finished_spans()
    assert (span.attributes or {})["doctrace.mean_chunk_tokens"] == 0
    assert (span.attributes or {})["doctrace.max_chunk_tokens"] == 0
