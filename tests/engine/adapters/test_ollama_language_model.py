from dataclasses import dataclass, field
from typing import Any

import httpx
import ollama
import pytest
from pydantic import BaseModel

from doctrace.engine.adapters.ollama.language_model import OllamaLanguageModel
from doctrace.engine.ports.language_model import (
    ChatMessage,
    LanguageModelError,
    LanguageModelOutputError,
    LanguageModelUnavailableError,
    TokenUsage,
)

MESSAGES = [
    ChatMessage(role="system", content="You answer in JSON."),
    ChatMessage(role="user", content="Say x."),
]


class _Reply(BaseModel):
    answer: str


@dataclass
class _Message:
    content: str


@dataclass
class _ChatResponse:
    message: _Message
    prompt_eval_count: int | None
    eval_count: int | None


@dataclass
class _StubClient:
    """Stands in for `ollama.Client`: records each chat call and returns a fixed reply."""

    content: str = '{"answer": "x"}'
    calls: list[dict[str, Any]] = field(default_factory=list)

    def chat(self, **kwargs: Any) -> _ChatResponse:  # noqa: ANN401 - ollama's keyword arguments
        self.calls.append(kwargs)
        return _ChatResponse(_Message(self.content), prompt_eval_count=120, eval_count=30)


@dataclass
class _FailingClient:
    error: Exception

    def chat(self, **kwargs: Any) -> _ChatResponse:  # noqa: ANN401, ARG002 - ollama's signature
        raise self.error


def _model(client: object) -> OllamaLanguageModel:
    return OllamaLanguageModel(client, model_name="m", context_tokens=8192)  # ty: ignore[invalid-argument-type]


def test_sends_schema_and_fixed_options() -> None:
    client = _StubClient()

    _model(client).generate(MESSAGES, _Reply)

    (call,) = client.calls
    assert call["model"] == "m"
    assert call["messages"] == [
        {"role": "system", "content": "You answer in JSON."},
        {"role": "user", "content": "Say x."},
    ]
    assert call["format"] == _Reply.model_json_schema()
    assert call["think"] is False
    assert call["options"] == {"temperature": 0, "num_ctx": 8192}
    assert call["stream"] is False


def test_returns_validated_value_and_usage() -> None:
    model = _model(_StubClient())

    output = model.generate(MESSAGES, _Reply)

    assert output.value == _Reply(answer="x")
    assert output.usage == TokenUsage(prompt_tokens=120, completion_tokens=30)
    assert model.model_name == "m"


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        ('{"answer": 5, "secret": "CONFIDENTIAL"}', "string_type at answer"),
        ("not json CONFIDENTIAL", "json_invalid"),
    ],
    ids=["wrong-type", "not-json"],
)
def test_invalid_reply_raises_output_error_without_text(content: str, reason: str) -> None:
    with pytest.raises(LanguageModelOutputError) as raised:
        _model(_StubClient(content=content)).generate(MESSAGES, _Reply)

    assert raised.value.reason == reason
    assert raised.value.usage == TokenUsage(prompt_tokens=120, completion_tokens=30)
    assert "CONFIDENTIAL" not in str(raised.value)


@pytest.mark.parametrize(
    "error",
    [ConnectionError(), httpx.ConnectTimeout("t"), httpx.ReadTimeout("t")],
    ids=["connection", "connect-timeout", "read-timeout"],
)
def test_unreachable_maps_to_unavailable(error: Exception) -> None:
    with pytest.raises(LanguageModelUnavailableError) as raised:
        _model(_FailingClient(error)).generate(MESSAGES, _Reply)

    assert raised.value.__cause__ is error


def test_rejection_maps_to_language_model_error() -> None:
    error = ollama.ResponseError("model 'm' not found SECRET")

    with pytest.raises(LanguageModelError) as raised:
        _model(_FailingClient(error)).generate(MESSAGES, _Reply)

    assert not isinstance(raised.value, LanguageModelUnavailableError)
    assert "SECRET" not in str(raised.value)
