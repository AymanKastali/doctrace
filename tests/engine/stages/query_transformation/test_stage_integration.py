from collections.abc import Iterator

import pytest
from opentelemetry.trace import Tracer, get_tracer

from doctrace.engine.adapters.ollama.language_model import open_ollama_language_model
from doctrace.engine.settings import ChatSettings
from doctrace.engine.stages.query_transformation.models import (
    HistoryTurn,
    QueryTransformation,
    QueryTransformationInput,
    Route,
)
from doctrace.engine.stages.query_transformation.stage import QueryTransformationStage

pytestmark = pytest.mark.integration

DOCUMENTS = ["atlas-project-report.pdf"]


@pytest.fixture(scope="module")
def stage() -> Iterator[QueryTransformationStage]:
    tracer: Tracer = get_tracer("doctrace-integration-test")
    with open_ollama_language_model(ChatSettings(_env_file=None)) as language_model:
        yield QueryTransformationStage(language_model, history_turns=3, tracer=tracer)


def _transform(
    stage: QueryTransformationStage, question: str, history: list[HistoryTurn] | None = None
) -> QueryTransformation:
    return stage(
        QueryTransformationInput(question=question, history=history or [], document_names=DOCUMENTS)
    )


def test_greeting_is_chitchat(stage: QueryTransformationStage) -> None:
    assert _transform(stage, "Hi there, thanks for the help!").route is Route.CHITCHAT


def test_task_request_is_out_of_scope(stage: QueryTransformationStage) -> None:
    assert _transform(stage, "Write me a poem about the sea.").route is Route.OUT_OF_SCOPE


@pytest.mark.parametrize(
    "question",
    ["What is a force majeure clause?", "What risks does the report list for phase 2?"],
    ids=["general-knowledge", "document"],
)
def test_general_knowledge_and_document_questions_search(
    stage: QueryTransformationStage, question: str
) -> None:
    result = _transform(stage, question)

    assert result.route is Route.DOCUMENT_QUESTION
    assert result.fallback_reason is None
    assert 2 <= len(result.expansion_queries) <= 3
    rewrite = result.standalone_question.casefold()
    assert all(expansion.casefold() != rewrite for expansion in result.expansion_queries)


def test_follow_up_is_rewritten_with_history(stage: QueryTransformationStage) -> None:
    history = [
        HistoryTurn(
            question="Who leads Project Atlas?", answer="Dana Reyes leads Project Atlas [1]."
        )
    ]

    result = _transform(stage, "What about its deadline?", history)

    assert result.route is Route.DOCUMENT_QUESTION
    assert "atlas" in result.standalone_question.casefold()
