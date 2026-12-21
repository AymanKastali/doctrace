import pytest

from doctrace.api.ingestion.failures import IngestionFailedError, failure_reason
from doctrace.engine.documents import (
    IndexingError,
    NoTextLayerError,
    PdfConversionError,
    ServiceUnavailableError,
)

TRACE_ID = "0af7651916cd43dd8448eb211c80319c"


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (NoTextLayerError(), "no text layer (scanned PDFs are not supported)"),
        (
            PdfConversionError("docling could not convert: corrupt"),
            "docling could not convert: corrupt",
        ),
        (IndexingError("qdrant upsert failed: X"), "qdrant upsert failed: X"),
        (ServiceUnavailableError("embedding failed"), "embedding failed"),
        (IngestionFailedError("upload file missing"), "upload file missing"),
        (RuntimeError("secret internals"), f"unexpected error (trace {TRACE_ID})"),
    ],
    ids=["no-text", "conversion", "indexing", "unavailable", "ingestion-failure", "unexpected"],
)
def test_failure_reason_texts(error: BaseException, expected: str) -> None:
    assert failure_reason(error, TRACE_ID) == expected
