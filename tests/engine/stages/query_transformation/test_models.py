import pytest
from pydantic import ValidationError

from doctrace.engine.stages.query_transformation.models import (
    QueryTransformation,
    QueryTransformationInput,
    Route,
    TransformationReply,
)


def _reply(
    route: str, expansions: list[str], rewrite: str = "What is the budget?"
) -> TransformationReply:
    return TransformationReply.model_validate(
        {"route": route, "standalone_question": rewrite, "expansion_queries": expansions}
    )


@pytest.mark.parametrize("count", [1, 4])
def test_document_reply_needs_two_to_three_expansions(count: int) -> None:
    with pytest.raises(ValidationError):
        _reply("document_question", [f"q{n}" for n in range(count)])


@pytest.mark.parametrize("count", [2, 3])
def test_document_reply_accepts_two_or_three_expansions(count: int) -> None:
    assert (
        len(_reply("document_question", [f"q{n}" for n in range(count)]).expansion_queries) == count
    )


def test_chitchat_reply_allows_no_expansions() -> None:
    assert _reply("chitchat", []).route is Route.CHITCHAT


def test_reply_rejects_unknown_route() -> None:
    with pytest.raises(ValidationError):
        _reply("weather", [])


@pytest.mark.parametrize("rewrite", ["  ", "a" * 4001], ids=["blank", "oversized"])
def test_reply_rejects_blank_and_oversized_rewrite(rewrite: str) -> None:
    with pytest.raises(ValidationError):
        _reply("chitchat", [], rewrite=rewrite)


def test_queries_dedupe_case_and_whitespace() -> None:
    transformation = QueryTransformation(
        route=Route.DOCUMENT_QUESTION,
        standalone_question="What is the budget?",
        expansion_queries=["what is  the BUDGET?", "Budget total"],
        fallback_reason=None,
        model_name="m",
        prompt_tokens=None,
        completion_tokens=None,
        elapsed_ms=1.0,
    )

    assert transformation.queries == ["What is the budget?", "Budget total"]
    assert transformation.model_dump()["queries"] == ["What is the budget?", "Budget total"]


def test_input_needs_a_document() -> None:
    with pytest.raises(ValidationError):
        QueryTransformationInput(question="Who wrote it?", document_names=[])
