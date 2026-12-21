"""The port LLM stages use to get a shaped reply from a chat model; Ollama implements it."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import BaseModel

from doctrace.engine.frozen_model import FrozenModel

if TYPE_CHECKING:
    from collections.abc import Sequence


class ChatMessage(FrozenModel):
    role: Literal["system", "user"]
    content: str


class TokenUsage(FrozenModel):
    """Tokens the call read and wrote; `None` when the server does not report a count."""

    prompt_tokens: int | None
    completion_tokens: int | None


@dataclass(frozen=True, slots=True)
class StructuredOutput[T: BaseModel]:
    value: T
    usage: TokenUsage


class LanguageModelError(Exception):
    """The language model call failed; the message names the error type, never the text."""


class LanguageModelUnavailableError(LanguageModelError):
    """The language model server could not be reached or did not answer in time."""


class LanguageModelOutputError(LanguageModelError):
    """The reply did not match the requested shape; `reason` names error types and fields only."""

    def __init__(self, reason: str, usage: TokenUsage) -> None:
        super().__init__(reason)
        self.reason = reason
        self.usage = usage


class StructuredLanguageModel(Protocol):
    @property
    def model_name(self) -> str:
        """The chat model's identifier, recorded with every result it produces."""
        ...

    def generate[T: BaseModel](
        self, messages: Sequence[ChatMessage], output_type: type[T]
    ) -> StructuredOutput[T]:
        """The model's reply to `messages`, decoded and validated as `output_type`.

        Raises `LanguageModelUnavailableError` when the server is unreachable,
        `LanguageModelOutputError` when the reply fails `output_type` validation, and
        `LanguageModelError` when the server rejects the request.
        """
        ...
