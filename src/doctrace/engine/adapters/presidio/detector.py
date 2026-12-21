"""Finds PII in a question with Presidio's pattern recognizers on spaCy's small English model.

The spaCy model is an installed package, so Presidio loads it from disk and never downloads it.
"""

import os

# Offline rule: tldextract (used by Presidio's email recognizer) reads this once, at import, and
# an empty value means its bundled Public Suffix List snapshot instead of an HTTP fetch.
os.environ.setdefault("TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS", "")

from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider

from doctrace.engine.ports.pii_detector import PiiEntity

LANGUAGE = "en"
SPACY_MODEL = "en_core_web_sm"
# Pattern-based types only; names are never reported, and US_DRIVER_LICENSE matches almost any
# short alphanumeric word.
REPORTED_ENTITIES = (
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "IBAN_CODE",
    "IP_ADDRESS",
    "US_SSN",
    "US_ITIN",
    "US_PASSPORT",
    "UK_NHS",
)


class PresidioPiiDetector:
    def __init__(self, score_threshold: float) -> None:
        self._score_threshold = score_threshold
        nlp_configuration = {
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": LANGUAGE, "model_name": SPACY_MODEL}],
        }
        nlp_engine = NlpEngineProvider(nlp_configuration=nlp_configuration).create_engine()
        self._analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=[LANGUAGE])

    def detect(self, text: str) -> list[PiiEntity]:
        findings = self._analyzer.analyze(
            text=text,
            language=LANGUAGE,
            entities=list(REPORTED_ENTITIES),
            score_threshold=self._score_threshold,
        )
        entities = [
            PiiEntity(
                entity_type=finding.entity_type,
                start=finding.start,
                end=finding.end,
                score=finding.score,
            )
            for finding in findings
        ]
        return sorted(entities, key=lambda entity: entity.start)
