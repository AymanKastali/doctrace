"""The pipeline with the real Docling converter and tokenizer, offline (needs `make models`)."""

import uuid
from pathlib import Path

import pytest
from fake_embedder import FakeEmbedder
from fake_vector_index import FakeVectorIndex
from opentelemetry.trace import NoOpTracer

from doctrace.api.ingestion.jobs import IngestionJob
from doctrace.api.ingestion.pipeline import IngestionPipeline, build_stages
from doctrace.api.settings import ApiSettings

pytestmark = [
    pytest.mark.models,
    # Docling's own pipeline reads its deprecated `generate_table_images` option.
    pytest.mark.filterwarnings("ignore:This field is deprecated:DeprecationWarning"),
]

REPOSITORY_ROOT = Path(__file__).parents[3]
TEXT_PDF = REPOSITORY_ROOT / "tests" / "engine" / "fixtures" / "text.pdf"


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")


def test_pipeline_runs_text_pdf_end_to_end() -> None:
    settings = ApiSettings(
        _env_file=None,
        models_dir=REPOSITORY_ROOT / "models",
        qdrant_api_key="unused",
        postgres_password="unused",
    )
    index = FakeVectorIndex()
    embedder = FakeEmbedder(dimensions=settings.embedding_dimensions)
    pipeline = IngestionPipeline(lambda: build_stages(settings, index, embedder, NoOpTracer()))
    job = IngestionJob(
        version_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        version_number=1,
        filename="text.pdf",
        previous_version_id=None,
    )

    outcome = pipeline.run(job, TEXT_PDF.read_bytes())

    assert outcome.page_count == 3
    assert outcome.chunk_count > 0
    assert outcome.chunks_embedded == outcome.chunk_count
    assert len(index.points_of(job.version_id)) == outcome.chunk_count
