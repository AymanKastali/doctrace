"""Checks that a rewrite kept every number and quoted term of the question it rewrote.

Names and dates in prose are left to the prompt: finding them would need NER, and the fallback
to the original question is always safe.
"""

import re

NUMBER_PATTERN = re.compile(r"\d+(?:[.,]\d+)*")
QUOTED_SPAN_PATTERNS = (
    re.compile(r'"([^"]+)"'),
    re.compile(r"“([^”]+)”"),
    # Single quotes only outside words: the apostrophes in "what's" and "company's" are not quotes.
    re.compile(r"(?<!\w)'([^']+)'(?!\w)"),
)


def drops_preserved_terms(question: str, rewrite: str) -> bool:
    """Whether `rewrite` lost a number (matched whole) or a quoted span (any case) of `question`."""
    drops_a_number = any(
        not _contains_number(rewrite, number) for number in NUMBER_PATTERN.findall(question)
    )
    folded_rewrite = rewrite.casefold()
    drops_a_quote = any(span.casefold() not in folded_rewrite for span in _quoted_spans(question))
    return drops_a_number or drops_a_quote


def _contains_number(text: str, number: str) -> bool:
    """Whether `number` appears in `text` on its own, not as part of a longer number."""
    # Not after a digit or digit-and-separator, not before a digit or separator-and-digit.
    whole_number = rf"(?<!\d)(?<!\d[.,]){re.escape(number)}(?![.,]?\d)"
    return re.search(whole_number, text) is not None


def _quoted_spans(text: str) -> list[str]:
    return [span for pattern in QUOTED_SPAN_PATTERNS for span in pattern.findall(text)]
