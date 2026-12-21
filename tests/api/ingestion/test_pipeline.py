import uuid
from dataclasses import dataclass, field

import pytest
from document_builder import TextSpec, build_document

from doctrace.api.ingestion.jobs import IngestionJob
from doctrace.api.ingestion.pipeline import IngestionPipeline, IngestionStages
from doctrace.engine.documents import (
    ChunkedDocument,
    NormalizationReport,
    NormalizedDocument,
    NoTextLayerError,
    PageCoverage,
    ParsedDocument,
)
from doctrace.engine.stages.chunking.models import ChunkInput
from doctrace.engine.stages.indexing.models import IndexInput, IndexResult
from doctrace.engine.stages.parsing.models import ParseInput

JOB = IngestionJob(
    version_id=uuid.uuid4(),
    document_id=uuid.uuid4(),
    version_number=2,
    filename="guide.pdf",
    previous_version_id=uuid.uuid4(),
)
COVERAGE = PageCoverage(page_count=3, failed_pages=[], pages_without_text=[])


@dataclass
class _RecordingStages:
    """Fake stages that record their inputs and return fixed documents."""

    parse_inputs: list[ParseInput] = field(default_factory=list)
    index_inputs: list[IndexInput] = field(default_factory=list)
    parse_error: Exception | None = None

    def parse(self, parse_input: ParseInput) -> ParsedDocument:
        self.parse_inputs.append(parse_input)
        if self.parse_error is not None:
            raise self.parse_error
        document = build_document([[TextSpec("Body text.")]])
        return ParsedDocument(
            document=document, page_coverage=COVERAGE, text_item_count=1, text_char_count=10
        )

    def normalize(self, parsed: ParsedDocument) -> NormalizedDocument:
        report = NormalizationReport(changed_item_count=0, furniture=[])
        return NormalizedDocument(
            document=parsed.document, page_coverage=parsed.page_coverage, report=report
        )

    def chunk(self, chunk_input: ChunkInput) -> ChunkedDocument:
        assert chunk_input.document_id == JOB.document_id
        assert chunk_input.filename == JOB.filename
        return ChunkedDocument(chunks=[], max_tokens=512, oversized_chunk_count=0)

    def index(self, index_input: IndexInput) -> IndexResult:
        self.index_inputs.append(index_input)
        return IndexResult(
            version_id=index_input.version_id,
            point_count=7,
            reused_count=2,
            embedded_count=5,
            embed_ms=40.0,
            upsert_ms=50.0,
        )

    def as_stages(self) -> IngestionStages:
        return IngestionStages(
            parse=self.parse, normalize=self.normalize, chunk=self.chunk, index=self.index
        )


def _pipeline(stages: _RecordingStages, builds: list[int] | None = None) -> IngestionPipeline:
    build_calls = builds if builds is not None else []

    def build() -> IngestionStages:
        build_calls.append(1)
        return stages.as_stages()

    return IngestionPipeline(build)


def test_run_returns_counts_and_all_five_durations() -> None:
    outcome = _pipeline(_RecordingStages()).run(JOB, b"%PDF-1.7")

    assert outcome.page_count == 3
    assert outcome.chunk_count == 0
    assert outcome.chunks_embedded == 5
    assert set(outcome.stage_durations_ms) == {"parse", "normalize", "chunk", "embed", "upsert"}
    assert (outcome.stage_durations_ms["embed"], outcome.stage_durations_ms["upsert"]) == (
        40.0,
        50.0,
    )
    assert all(duration >= 0 for duration in outcome.stage_durations_ms.values())


def test_parse_gets_the_pdf_and_filename() -> None:
    stages = _RecordingStages()

    _pipeline(stages).run(JOB, b"%PDF-1.7")

    assert stages.parse_inputs == [ParseInput(pdf=b"%PDF-1.7", filename="guide.pdf")]


def test_stages_built_once_across_runs() -> None:
    builds: list[int] = []
    pipeline = _pipeline(_RecordingStages(), builds)

    pipeline.run(JOB, b"%PDF-1.7")
    pipeline.run(JOB, b"%PDF-1.7")

    assert builds == [1]


def test_stages_not_built_before_first_run() -> None:
    builds: list[int] = []

    _pipeline(_RecordingStages(), builds)

    assert builds == []


def test_index_gets_previous_version_id_from_job() -> None:
    stages = _RecordingStages()

    _pipeline(stages).run(JOB, b"%PDF-1.7")

    (index_input,) = stages.index_inputs
    assert index_input.version_id == JOB.version_id
    assert index_input.previous_version_id == JOB.previous_version_id


def test_stage_error_propagates() -> None:
    stages = _RecordingStages(parse_error=NoTextLayerError())

    with pytest.raises(NoTextLayerError):
        _pipeline(stages).run(JOB, b"%PDF-1.7")

    assert stages.index_inputs == []
