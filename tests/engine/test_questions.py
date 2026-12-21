import pytest
from pydantic import TypeAdapter, ValidationError

from doctrace.engine.questions import MAX_QUESTION_CHARACTERS, Question

QUESTION = TypeAdapter(Question)


def test_question_accepts_typed_text() -> None:
    assert QUESTION.validate_python("  What is X?  ") == "  What is X?  "


def test_question_rejects_empty() -> None:
    with pytest.raises(ValidationError):
        QUESTION.validate_python("")


def test_question_rejects_blank() -> None:
    with pytest.raises(ValidationError):
        QUESTION.validate_python("   \n")


def test_question_rejects_over_limit() -> None:
    assert MAX_QUESTION_CHARACTERS == 4000
    assert QUESTION.validate_python("a" * 4000) == "a" * 4000
    with pytest.raises(ValidationError):
        QUESTION.validate_python("a" * 4001)
