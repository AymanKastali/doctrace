from pathlib import Path

import pytest
from opentelemetry.sdk.trace import TracerProvider
from streamlit.testing.v1 import AppTest

from doctrace.core import observability

APP = Path(__file__).parents[2] / "src" / "doctrace" / "ui" / "app.py"


def test_page_renders_without_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    # The global tracer provider is set once per process; the UI must not claim it for the suite.
    monkeypatch.setattr(observability, "configure_tracing", lambda *_: TracerProvider())
    app = AppTest.from_file(str(APP)).run()
    assert not app.exception
    assert app.title[0].value == "doctrace"
