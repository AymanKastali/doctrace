"""The question a user types into the chat, and how many search queries one question becomes."""

from typing import Annotated

from pydantic import StringConstraints

MAX_QUESTION_CHARACTERS = 4000
VISIBLE_CHARACTER_PATTERN = r"\S"  # searched, not matched: rejects empty and whitespace-only text
MAX_EXPANSION_QUERIES = 3
# The standalone question and its expansions, as query transformation produces them.
MAX_SEARCH_QUERIES = 1 + MAX_EXPANSION_QUERIES

# Not stripped: detected PII offsets index the text exactly as typed.
type Question = Annotated[
    str, StringConstraints(max_length=MAX_QUESTION_CHARACTERS, pattern=VISIBLE_CHARACTER_PATTERN)
]
