"""Asks an Ollama chat model for a reply shaped by a JSON schema, then validates it."""

from contextlib import contextmanager
from typing import TYPE_CHECKING

import ollama
from pydantic import BaseModel, ValidationError

from doctrace.engine.adapters.ollama.client_errors import REJECTED_ERRORS, UNREACHABLE_ERRORS
from doctrace.engine.ports.language_model import (
    LanguageModelError,
    LanguageModelOutputError,
    LanguageModelUnavailableError,
    StructuredOutput,
    TokenUsage,
)

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from pydantic_core import ErrorDetails

    from doctrace.engine.ports.language_model import ChatMessage
    from doctrace.engine.settings import ChatSettings

# Structured replies classify or judge, so the same prompt must always get the same answer.
DETERMINISTIC_TEMPERATURE = 0


@contextmanager
def open_ollama_language_model(settings: ChatSettings) -> Generator[OllamaLanguageModel]:
    """Yield a language model on its own Ollama client; close the client on exit."""
    with ollama.Client(
        host=str(settings.ollama_url), timeout=settings.llm_timeout_seconds
    ) as client:
        yield OllamaLanguageModel(client, settings.llm_model, settings.llm_context_tokens)


class OllamaLanguageModel:
    """Implements `StructuredLanguageModel` with Ollama's structured outputs (`format`)."""

    def __init__(self, client: ollama.Client, model_name: str, context_tokens: int) -> None:
        self._client = client
        self._model_name = model_name
        self._context_tokens = context_tokens

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate[T: BaseModel](
        self, messages: Sequence[ChatMessage], output_type: type[T]
    ) -> StructuredOutput[T]:
        response = self._chat(messages, output_type)
        usage = TokenUsage(
            prompt_tokens=response.prompt_eval_count, completion_tokens=response.eval_count
        )
        reply_text = response.message.content or ""
        try:
            value = output_type.model_validate_json(reply_text)
        except ValidationError as error:
            raise LanguageModelOutputError(_validation_reason(error), usage) from error
        return StructuredOutput(value=value, usage=usage)

    def _chat(
        self, messages: Sequence[ChatMessage], output_type: type[BaseModel]
    ) -> ollama.ChatResponse:
        try:
            return self._client.chat(
                model=self._model_name,
                messages=[message.model_dump() for message in messages],
                format=output_type.model_json_schema(),
                think=False,  # classifying and judging need no reasoning trace, only latency
                options={"temperature": DETERMINISTIC_TEMPERATURE, "num_ctx": self._context_tokens},
                stream=False,
            )
        except UNREACHABLE_ERRORS as error:
            raise LanguageModelUnavailableError(self._failure_message(error)) from error
        except REJECTED_ERRORS as error:
            raise LanguageModelError(self._failure_message(error)) from error

    def _failure_message(self, error: Exception) -> str:
        # Only the error type: the server's message may quote the prompt.
        return f"{self._model_name} call failed: {type(error).__name__}"


def _validation_reason(error: ValidationError) -> str:
    """Each error's type and field path, never its message or input: both may quote the reply."""
    return "; ".join(
        _describe_validation_error(details)
        for details in error.errors(include_input=False, include_url=False)
    )


def _describe_validation_error(details: ErrorDetails) -> str:
    field_path = ".".join(map(str, details["loc"]))
    if not field_path:
        return details["type"]
    return f"{details['type']} at {field_path}"
