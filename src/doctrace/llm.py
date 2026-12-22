"""The local chat model (Ollama), asked for free text or for JSON matching a Pydantic model."""

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

if TYPE_CHECKING:
    import ollama

# Same prompt, same answer: rewriting, answering from sources and judging need no creativity.
TEMPERATURE = 0
# One context size for every call: Ollama reloads the model whenever it changes.
CONTEXT_TOKENS = 8192


class LanguageModel:
    def __init__(self, client: ollama.Client, model_name: str) -> None:
        self._client = client
        self._model_name = model_name

    def reply(self, system_prompt: str, user_message: str) -> str:
        return self._chat(system_prompt, user_message, reply_schema=None)

    def reply_as[T: BaseModel](
        self, system_prompt: str, user_message: str, reply_type: type[T]
    ) -> T:
        """Raises `pydantic.ValidationError` when the model's JSON does not match `reply_type`."""
        reply_json = self._chat(system_prompt, user_message, reply_type.model_json_schema())
        return reply_type.model_validate_json(reply_json)

    def _chat(
        self, system_prompt: str, user_message: str, reply_schema: dict[str, Any] | None
    ) -> str:
        response = self._client.chat(
            model=self._model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            format=reply_schema,
            think=False,  # answers only, no reasoning trace: lower latency
            options={"temperature": TEMPERATURE, "num_ctx": CONTEXT_TOKENS},
        )
        return response.message.content or ""
