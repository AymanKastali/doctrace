"""Query transformation stage: a guarded question → a route, a standalone rewrite and expansions.

One structured language model call does all three. Whenever its reply cannot be trusted, the
stage searches with the original question instead: searching is always safe, refusing is not.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import structlog

from doctrace.core.timing import timed
from doctrace.engine.ports.language_model import LanguageModelOutputError
from doctrace.engine.stages.query_transformation.models import (
    QueryTransformation,
    Route,
    TransformationReply,
)
from doctrace.engine.stages.query_transformation.preserved_terms import drops_preserved_terms
from doctrace.engine.stages.query_transformation.prompt import build_messages

if TYPE_CHECKING:
    from collections.abc import Sequence

    from opentelemetry.trace import Tracer

    from doctrace.engine.ports.language_model import (
        ChatMessage,
        StructuredLanguageModel,
        TokenUsage,
    )
    from doctrace.engine.stages.query_transformation.models import (
        HistoryTurn,
        QueryTransformationInput,
    )

logger = structlog.get_logger(__name__)

INVALID_OUTPUT_REASON = "invalid_model_output"
DROPPED_TERMS_REASON = "rewrite_dropped_terms"


class QueryTransformationStage:
    def __init__(
        self, language_model: StructuredLanguageModel, history_turns: int, tracer: Tracer
    ) -> None:
        self._language_model = language_model
        self._history_turns = history_turns
        self._tracer = tracer

    def __call__(self, transformation_input: QueryTransformationInput) -> QueryTransformation:
        with self._tracer.start_as_current_span("chat.query_transformation") as span:
            question = transformation_input.question
            messages = build_messages(
                question,
                self._recent_history(transformation_input.history),
                transformation_input.document_names,
            )
            (rewrite, usage), elapsed_ms = timed(lambda: self._transform(question, messages))
            transformation = QueryTransformation(
                route=rewrite.route,
                standalone_question=rewrite.standalone_question,
                expansion_queries=rewrite.expansion_queries,
                fallback_reason=rewrite.fallback_reason,
                model_name=self._language_model.model_name,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                elapsed_ms=elapsed_ms,
            )
            span.set_attributes(_span_attributes(transformation))
            _log_transformation(transformation)
            return transformation

    def _recent_history(self, history: list[HistoryTurn]) -> Sequence[HistoryTurn]:
        # Guarded: history[-0:] would be the whole list, not none of it.
        if self._history_turns == 0:
            return []
        return history[-self._history_turns :]

    def _transform(
        self, question: str, messages: Sequence[ChatMessage]
    ) -> tuple[_Rewrite, TokenUsage]:
        """The rewrite to search with and the call's token usage, falling back on invalid output.

        The fallback happens here, inside the timed call, so it still reports how long it took.
        """
        try:
            output = self._language_model.generate(messages, TransformationReply)
        except LanguageModelOutputError as error:
            return _fallback_to_question(question, error.reason), error.usage
        return _rewrite_from_reply(question, output.value), output.usage


@dataclass(frozen=True, slots=True)
class _Rewrite:
    route: Route
    standalone_question: str
    expansion_queries: list[str]
    fallback_reason: str | None


def _fallback_to_question(question: str, validation_reason: str) -> _Rewrite:
    return _Rewrite(
        route=Route.DOCUMENT_QUESTION,
        standalone_question=question,
        expansion_queries=[],
        fallback_reason=f"{INVALID_OUTPUT_REASON}: {validation_reason}",
    )


def _rewrite_from_reply(question: str, reply: TransformationReply) -> _Rewrite:
    if reply.route is not Route.DOCUMENT_QUESTION:
        # Only document questions are searched, so only they keep expansion queries.
        return _Rewrite(
            route=reply.route,
            standalone_question=reply.standalone_question,
            expansion_queries=[],
            fallback_reason=None,
        )
    if drops_preserved_terms(question, reply.standalone_question):
        return _Rewrite(
            route=reply.route,
            standalone_question=question,
            expansion_queries=reply.expansion_queries,
            fallback_reason=DROPPED_TERMS_REASON,
        )
    return _Rewrite(
        route=reply.route,
        standalone_question=reply.standalone_question,
        expansion_queries=reply.expansion_queries,
        fallback_reason=None,
    )


def _span_attributes(transformation: QueryTransformation) -> dict[str, int | float | str]:
    attributes: dict[str, int | float | str] = {
        "doctrace.query_route": transformation.route.value,
        "doctrace.query_expansion_count": len(transformation.expansion_queries),
        "doctrace.query_count": len(transformation.queries),
        "doctrace.llm_model": transformation.model_name,
        "doctrace.query_transformation_ms": transformation.elapsed_ms,
    }
    optional_attributes = {
        "doctrace.query_fallback_reason": transformation.fallback_reason,
        "doctrace.llm_prompt_tokens": transformation.prompt_tokens,
        "doctrace.llm_completion_tokens": transformation.completion_tokens,
    }
    # OpenTelemetry attributes cannot be None: an unknown value is left out.
    attributes.update(
        {key: value for key, value in optional_attributes.items() if value is not None}
    )
    return attributes


def _log_transformation(transformation: QueryTransformation) -> None:
    logger.info(
        "query_transformed",
        route=transformation.route.value,
        expansion_count=len(transformation.expansion_queries),
        query_count=len(transformation.queries),
        fallback_reason=transformation.fallback_reason,
        prompt_tokens=transformation.prompt_tokens,
        completion_tokens=transformation.completion_tokens,
    )
