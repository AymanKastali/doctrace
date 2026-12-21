"""String rules for extracted text. Joining words hyphenated at a line end is Docling's job."""

import unicodedata

SOFT_HYPHEN = "\u00ad"


def clean_text(text: str) -> str:
    """Drop soft hyphens, apply NFKC (ligatures, full-width forms), collapse whitespace."""
    without_soft_hyphens = text.replace(SOFT_HYPHEN, "")
    compatible_text = unicodedata.normalize("NFKC", without_soft_hyphens)
    return " ".join(compatible_text.split())
