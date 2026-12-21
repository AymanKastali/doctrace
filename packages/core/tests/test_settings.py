import pytest
from pydantic import ValidationError

from doctrace_core.settings import CoreSettings


@pytest.fixture(autouse=True)
def _clear_doctrace_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in ("DOCTRACE_LOG_LEVEL", "DOCTRACE_LOG_FORMAT", "DOCTRACE_TRACE_EXPORTER"):
        monkeypatch.delenv(variable, raising=False)


def test_defaults() -> None:
    settings = CoreSettings(_env_file=None)
    assert (settings.log_level, settings.log_format, settings.trace_exporter) == (
        "INFO",
        "console",
        "console",
    )


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCTRACE_LOG_FORMAT", "json")
    monkeypatch.setenv("DOCTRACE_TRACE_EXPORTER", "none")
    settings = CoreSettings(_env_file=None)
    assert (settings.log_format, settings.trace_exporter) == ("json", "none")


def test_invalid_value_names_the_field(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCTRACE_LOG_FORMAT", "xml")
    with pytest.raises(ValidationError, match="log_format"):
        CoreSettings(_env_file=None)
