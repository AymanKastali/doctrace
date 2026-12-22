import pytest
from pydantic import BaseModel, ValidationError

from doctrace.steps.rewrite import RewrittenQuery, rewrite_query


class InvalidReplyModel:
    def reply_as[T: BaseModel](
        self, system_prompt: str, user_message: str, reply_type: type[T]
    ) -> T:
        return reply_type.model_validate_json("not json")


def test_search_queries_start_with_the_question_and_skip_repeats():
    rewritten = RewrittenQuery(
        standalone_question="Project Atlas deadline?",
        alternative_queries=["project  atlas DEADLINE?", "Atlas due date"],
    )

    assert rewritten.search_queries == ["Project Atlas deadline?", "Atlas due date"]


def test_invalid_model_reply_raises():
    with pytest.raises(ValidationError):
        rewrite_query(InvalidReplyModel(), "When is it due?", history=[])  # ty: ignore[invalid-argument-type]


def test_unchanged_query_searches_only_the_question():
    assert RewrittenQuery.unchanged("When is it due?").search_queries == ["When is it due?"]
