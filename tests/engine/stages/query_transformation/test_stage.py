import pytest
import structlog
from fake_language_model import FakeLanguageModel
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Tracer

from doctrace.engine.ports.language_model import (
    LanguageModelError,
    LanguageModelOutputError,
    LanguageModelUnavailableError,
    TokenUsage,
)
from doctrace.engine.stages.query_transformation.models import (
    HistoryTurn,
    QueryTransformation,
    QueryTransformationInput,
    Route,
    TransformationReply,
)
from doctrace.engine.stages.query_transformation.stage import QueryTransformationStage

QUESTION = 'What did "Project Atlas" cost in 2023?'
REWRITE = 'What did "Project Atlas" cost in 2023 in total?'
EXPANSIONS = ["Project Atlas 2023 spending", "Atlas budget 2023"]
DOCUMENTS = ["atlas-report.pdf"]


def _document_reply(rewrite: str = REWRITE) -> TransformationReply:
    return TransformationReply(
        route=Route.DOCUMENT_QUESTION, standalone_question=rewrite, expansion_queries=EXPANSIONS
    )


def _transform(
    model: FakeLanguageModel,
    tracer: Tracer,
    history: list[HistoryTurn] | None = None,
    history_turns: int = 3,
) -> QueryTransformation:
    stage = QueryTransformationStage(model, history_turns=history_turns, tracer=tracer)
    return stage(
        QueryTransformationInput(question=QUESTION, history=history or [], document_names=DOCUMENTS)
    )


def test_document_question_passes_through(tracer: Tracer) -> None:
    result = _transform(FakeLanguageModel(_document_reply()), tracer)

    assert result.route is Route.DOCUMENT_QUESTION
    assert result.standalone_question == REWRITE
    assert result.expansion_queries == EXPANSIONS
    assert len(result.queries) == 3
    assert result.fallback_reason is None
    assert result.prompt_tokens == 100
    assert result.completion_tokens == 20
    assert result.model_name == "fake/llm"


@pytest.mark.parametrize("route", [Route.CHITCHAT, Route.OUT_OF_SCOPE])
def test_non_document_routes_drop_expansions(route: Route, tracer: Tracer) -> None:
    reply = TransformationReply.model_construct(
        route=route, standalone_question="Hello!", expansion_queries=EXPANSIONS
    )

    result = _transform(FakeLanguageModel(reply), tracer)

    assert result.route is route
    assert result.expansion_queries == []
    assert result.queries == ["Hello!"]


def test_invalid_output_falls_back_to_the_question(tracer: Tracer) -> None:
    error = LanguageModelOutputError(
        "json_invalid", TokenUsage(prompt_tokens=90, completion_tokens=5)
    )

    result = _transform(FakeLanguageModel(error), tracer)

    assert result.route is Route.DOCUMENT_QUESTION
    assert result.standalone_question == QUESTION
    assert result.expansion_queries == []
    assert result.fallback_reason == "invalid_model_output: json_invalid"
    assert result.prompt_tokens == 90
    assert result.completion_tokens == 5
    assert result.elapsed_ms >= 0


def test_dropped_terms_fall_back_but_keep_expansions(tracer: Tracer) -> None:
    result = _transform(FakeLanguageModel(_document_reply("What did the project cost?")), tracer)

    assert result.standalone_question == QUESTION
    assert result.expansion_queries == EXPANSIONS
    assert result.fallback_reason == "rewrite_dropped_terms"


@pytest.mark.parametrize(
    "error", [LanguageModelUnavailableError("down"), LanguageModelError("rejected")]
)
def test_call_failures_propagate(error: LanguageModelError, tracer: Tracer) -> None:
    with pytest.raises(type(error)):
        _transform(FakeLanguageModel(error), tracer)


def _turns(count: int) -> list[HistoryTurn]:
    return [HistoryTurn(question=f"T{n}", answer=f"A{n}") for n in range(1, count + 1)]


def test_history_window_keeps_latest_turns(tracer: Tracer) -> None:
    model = FakeLanguageModel(_document_reply())

    _transform(model, tracer, history=_turns(5), history_turns=2)

    sent = model.calls[0][1].content
    assert "T4" in sent
    assert "T5" in sent
    assert "T3" not in sent


def test_zero_history_turns_sends_no_history(tracer: Tracer) -> None:
    model = FakeLanguageModel(_document_reply())

    _transform(model, tracer, history=_turns(2), history_turns=0)

    sent = model.calls[0][1].content
    assert all(text not in sent for text in ["T1", "T2", "A1", "A2"])


def test_span_and_log_carry_no_text(tracer: Tracer, span_exporter: InMemorySpanExporter) -> None:
    history = [HistoryTurn(question="H-SENTINEL", answer="A-SENTINEL")]
    fallback = LanguageModelOutputError(
        "json_invalid", TokenUsage(prompt_tokens=90, completion_tokens=5)
    )
    with structlog.testing.capture_logs() as logs:
        _transform(FakeLanguageModel(fallback), tracer, history=history)
        _transform(FakeLanguageModel(_document_reply()), tracer, history=history)

    fallback_span, passed_span = span_exporter.get_finished_spans()
    fallback_attributes = dict(fallback_span.attributes or {})
    passed_attributes = dict(passed_span.attributes or {})
    assert {fallback_span.name, passed_span.name} == {"chat.query_transformation"}
    assert (
        fallback_attributes["doctrace.query_fallback_reason"]
        == "invalid_model_output: json_invalid"
    )
    assert fallback_attributes["doctrace.llm_prompt_tokens"] == 90
    assert "doctrace.query_fallback_reason" not in passed_attributes
    assert passed_attributes["doctrace.query_route"] == "document_question"
    assert passed_attributes["doctrace.query_expansion_count"] == 2
    assert passed_attributes["doctrace.query_count"] == 3
    assert passed_attributes["doctrace.llm_model"] == "fake/llm"
    assert passed_attributes["doctrace.llm_completion_tokens"] == 20
    assert "doctrace.query_transformation_ms" in passed_attributes

    transformed_logs = [entry for entry in logs if entry["event"] == "query_transformed"]
    assert len(transformed_logs) == 2
    recorded = [*fallback_attributes.values(), *passed_attributes.values()]
    recorded += [value for entry in transformed_logs for value in entry.values()]
    for secret in ["Project Atlas", REWRITE, *EXPANSIONS, "H-SENTINEL", "A-SENTINEL"]:
        assert all(secret not in str(value) for value in recorded)
