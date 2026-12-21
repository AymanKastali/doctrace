"""A language model for stage tests: one fixed reply, or one error, whatever the prompt."""

from collections.abc import Sequence

from pydantic import BaseModel

from doctrace.engine.ports.language_model import (
    ChatMessage,
    LanguageModelError,
    StructuredOutput,
    TokenUsage,
)


class FakeLanguageModel:
    def __init__(
        self,
        reply: BaseModel | LanguageModelError,
        usage: TokenUsage = TokenUsage(prompt_tokens=100, completion_tokens=20),  # noqa: B008 - frozen value
        model_name: str = "fake/llm",
    ) -> None:
        self._reply = reply
        self._usage = usage
        self._model_name = model_name
        self.calls: list[list[ChatMessage]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate[T: BaseModel](
        self,
        messages: Sequence[ChatMessage],
        output_type: type[T],
    ) -> StructuredOutput[T]:
        self.calls.append(list(messages))
        if isinstance(self._reply, LanguageModelError):
            raise self._reply
        # An output_type instance passes through as is: model_construct replies stay unvalidated.
        return StructuredOutput(value=output_type.model_validate(self._reply), usage=self._usage)
