from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import doctrace
from doctrace.pipeline import RagPipeline
from doctrace.pipeline_trace import Trace

APP = Path(doctrace.__file__).with_name("app.py")


class FakePipeline:
    def __init__(self):
        self.indexed = set()

    def has_documents(self):
        return bool(self.indexed)

    def is_indexed(self, pdf, filename):
        return (pdf, filename) in self.indexed

    def ingest(self, pdf, filename):
        self.indexed.add((pdf, filename))
        return Trace()


@pytest.fixture
def app(monkeypatch):
    pipeline = FakePipeline()
    monkeypatch.setattr(RagPipeline, "from_settings", lambda settings: pipeline)
    return AppTest.from_file(APP, default_timeout=30)


def test_questions_wait_for_a_document_and_an_indexed_one_cannot_be_indexed_again(app):
    app.run()
    assert app.chat_input[0].disabled

    app.file_uploader[0].set_value(("report.pdf", b"v1", "application/pdf")).run()
    assert app.chat_input[0].disabled
    assert not app.button[0].disabled

    app.button[0].click().run()
    assert not app.chat_input[0].disabled
    assert app.button[0].disabled

    app.run()
    assert app.button[0].disabled

    app.file_uploader[0].set_value(("report.pdf", b"v2", "application/pdf")).run()
    assert not app.button[0].disabled
