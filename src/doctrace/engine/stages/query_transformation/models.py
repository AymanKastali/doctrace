from enum import StrEnum
from typing import Self

from pydantic import Field, computed_field, model_validator

from doctrace.engine.frozen_model import FrozenModel
from doctrace.engine.questions import Question

MIN_EXPANSION_QUERIES = 2
MAX_EXPANSION_QUERIES = 3


class Route(StrEnum):
    DOCUMENT_QUESTION = "document_question"
    CHITCHAT = "chitchat"
    OUT_OF_SCOPE = "out_of_scope"


class HistoryTurn(FrozenModel):
    question: Question
    answer: str


class QueryTransformationInput(FrozenModel):
    question: Question
    history: list[HistoryTurn] = Field(default_factory=list)  # oldest first
    document_names: list[str] = Field(min_length=1)


class TransformationReply(FrozenModel):
    """What the model is asked to produce; the same length limits as a typed question."""

    route: Route
    standalone_question: Question
    expansion_queries: list[Question] = Field(max_length=MAX_EXPANSION_QUERIES)

    @model_validator(mode="after")
    def _document_questions_need_expansions(self) -> Self:
        is_document_question = self.route is Route.DOCUMENT_QUESTION
        has_too_few_expansions = len(self.expansion_queries) < MIN_EXPANSION_QUERIES
        if is_document_question and has_too_few_expansions:
            message = (
                f"a document question needs at least {MIN_EXPANSION_QUERIES} expansion queries"
            )
            raise ValueError(message)
        return self


class QueryTransformation(FrozenModel):
    """The route, the rewrite and expansions, why it fell back if it did, and what the call cost."""

    route: Route
    standalone_question: str
    expansion_queries: list[str]
    fallback_reason: str | None
    model_name: str
    prompt_tokens: int | None
    completion_tokens: int | None
    elapsed_ms: float

    @computed_field
    @property
    def queries(self) -> list[str]:
        """What retrieval searches with: the standalone question first, then new expansions."""
        unique_queries: dict[str, str] = {}
        for query in [self.standalone_question, *self.expansion_queries]:
            unique_queries.setdefault(_comparison_key(query), query)
        return list(unique_queries.values())


def _comparison_key(query: str) -> str:
    """The query with case and runs of whitespace ignored."""
    return " ".join(query.split()).casefold()
