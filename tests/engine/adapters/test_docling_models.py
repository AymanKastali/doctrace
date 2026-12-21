"""The real converter and tokenizer, offline, on the PDF fixtures (needs `make models`)."""

import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer
from opentelemetry.trace import NoOpTracer, Tracer

from doctrace.engine.adapters.docling.converter import DoclingPdfConverter
from doctrace.engine.adapters.docling.tokenizer import load_embedding_tokenizer
from doctrace.engine.documents import Chunk, NoTextLayerError, PdfConversionError
from doctrace.engine.settings import EngineSettings
from doctrace.engine.stages.chunking.models import ChunkInput
from doctrace.engine.stages.chunking.stage import ChunkingStage
from doctrace.engine.stages.normalization.stage import NormalizationStage
from doctrace.engine.stages.parsing.models import ParseInput
from doctrace.engine.stages.parsing.stage import ParsingStage

pytestmark = [
    pytest.mark.models,
    # Docling's own pipeline reads its deprecated `generate_table_images` option.
    pytest.mark.filterwarnings("ignore:This field is deprecated:DeprecationWarning"),
]

FIXTURES = Path(__file__).parents[1] / "fixtures"
REPOSITORY_ROOT = Path(__file__).parents[3]


@pytest.fixture(autouse=True, scope="module")
def _offline() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
        yield


@pytest.fixture(scope="module")
def settings() -> EngineSettings:
    return EngineSettings(_env_file=None, models_dir=REPOSITORY_ROOT / "models")


@pytest.fixture(scope="module")
def converter(settings: EngineSettings) -> DoclingPdfConverter:
    return DoclingPdfConverter(settings)


@pytest.fixture(scope="module")
def tokenizer(settings: EngineSettings) -> BaseTokenizer:
    return load_embedding_tokenizer(settings)


@pytest.fixture(scope="module")
def tracer() -> Tracer:
    return NoOpTracer()


def _process(
    pdf: bytes, converter: DoclingPdfConverter, tokenizer: BaseTokenizer, tracer: Tracer
) -> tuple[list[Chunk], int]:
    parsed = ParsingStage(converter, tracer)(ParseInput(pdf=pdf, filename="text.pdf"))
    normalized = NormalizationStage(tracer)(parsed)
    request = ChunkInput(document_id=uuid.uuid4(), filename="text.pdf", normalized=normalized)
    chunked = ChunkingStage(tokenizer, tracer)(request)
    return chunked.chunks, chunked.oversized_chunk_count


def test_text_pdf_end_to_end(
    converter: DoclingPdfConverter, tokenizer: BaseTokenizer, tracer: Tracer
) -> None:
    chunks, oversized_chunk_count = _process(
        (FIXTURES / "text.pdf").read_bytes(), converter, tokenizer, tracer
    )

    texts = [chunk.text for chunk in chunks]
    assert not any("ACME Annual Report" in text or "Page 1 of 3" in text for text in texts)
    assert any("1.1 Scope" in chunk.section_path for chunk in chunks)
    assert any("document" in text and "efficient" in text for text in texts)
    assert not any("docu- ment" in text for text in texts)
    assert all(1 <= chunk.page_start <= chunk.page_end <= 3 for chunk in chunks)
    table_chunks = [chunk for chunk in chunks if "Revenue" in chunk.text]
    assert table_chunks
    assert all(chunk.page_start == 3 for chunk in table_chunks)
    assert all(chunk.section_path == ["3 Figures"] for chunk in table_chunks)
    assert oversized_chunk_count == 0


def test_hashes_are_deterministic(
    converter: DoclingPdfConverter, tokenizer: BaseTokenizer, tracer: Tracer
) -> None:
    pdf = (FIXTURES / "text.pdf").read_bytes()

    first, _ = _process(pdf, converter, tokenizer, tracer)
    second, _ = _process(pdf, converter, tokenizer, tracer)

    assert [chunk.content_hash for chunk in first] == [chunk.content_hash for chunk in second]


def test_scanned_pdf_has_no_text_layer(converter: DoclingPdfConverter, tracer: Tracer) -> None:
    pdf = (FIXTURES / "scanned.pdf").read_bytes()

    with pytest.raises(NoTextLayerError):
        ParsingStage(converter, tracer)(ParseInput(pdf=pdf, filename="scanned.pdf"))


def test_corrupt_bytes_fail_conversion(converter: DoclingPdfConverter) -> None:
    pdf = b"%PDF-1.7 not really"

    with pytest.raises(PdfConversionError) as error:
        converter.convert(pdf, "corrupt.pdf")

    assert "not really" not in str(error.value)


def test_timeout_fails_the_document(settings: EngineSettings) -> None:
    impatient = DoclingPdfConverter(settings.model_copy(update={"parse_timeout_seconds": 0.001}))

    with pytest.raises(PdfConversionError):
        impatient.convert((FIXTURES / "text.pdf").read_bytes(), "text.pdf")
