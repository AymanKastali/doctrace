"""The real Presidio detector on spaCy's small English model, an installed package (no download)."""

import os
import socket

import pytest

from doctrace.engine.adapters.presidio.detector import PresidioPiiDetector


@pytest.fixture(scope="module")
def detector() -> PresidioPiiDetector:
    return PresidioPiiDetector(score_threshold=0.4)


def test_reports_email_phone_and_iban(detector: PresidioPiiDetector) -> None:
    question = "Mail jane.doe@example.com or call 212-555-0123, IBAN GB82 WEST 1234 5698 7654 32"

    entities = detector.detect(question)

    matched = {entity.entity_type: question[entity.start : entity.end] for entity in entities}
    assert matched["EMAIL_ADDRESS"] == "jane.doe@example.com"
    assert matched["PHONE_NUMBER"] == "212-555-0123"
    assert matched["IBAN_CODE"] == "GB82 WEST 1234 5698 7654 32"
    assert [entity.start for entity in entities] == sorted(entity.start for entity in entities)


def test_person_names_are_not_reported(detector: PresidioPiiDetector) -> None:
    assert detector.detect("What did John Smith decide?") == []


def test_numbers_in_a_document_question_are_not_pii(detector: PresidioPiiDetector) -> None:
    assert detector.detect("Revenue grew 12% in 2023 to 4,500,000 on page 12") == []


def test_threshold_drops_weak_matches() -> None:
    assert PresidioPiiDetector(score_threshold=0.5).detect("212-555-0123") == []


def test_runs_offline(detector: PresidioPiiDetector, monkeypatch: pytest.MonkeyPatch) -> None:
    # Imported here: a module-level import would load tldextract before the adapter configures it.
    import tldextract  # noqa: PLC0415

    def refuse_connection(*_args: object) -> None:
        message = "network blocked in this test"
        raise OSError(message)

    monkeypatch.setattr(socket.socket, "connect", refuse_connection)

    entities = detector.detect("write to a.b@example.co.uk")

    assert os.environ["TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS"] == ""
    assert tldextract.tldextract.TLD_EXTRACTOR.suffix_list_urls == ()
    assert [entity.entity_type for entity in entities] == ["EMAIL_ADDRESS"]
