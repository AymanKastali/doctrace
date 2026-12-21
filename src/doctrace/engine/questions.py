"""The question a user types into the chat, as every chat-side stage receives it."""

from typing import Annotated

from pydantic import StringConstraints

MAX_QUESTION_CHARACTERS = 4000
VISIBLE_CHARACTER_PATTERN = r"\S"  # searched, not matched: rejects empty and whitespace-only text

# Not stripped: detected PII offsets index the text exactly as typed.
type Question = Annotated[
    str, StringConstraints(max_length=MAX_QUESTION_CHARACTERS, pattern=VISIBLE_CHARACTER_PATTERN)
]
