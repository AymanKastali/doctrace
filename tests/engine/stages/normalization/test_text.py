import pytest

from doctrace.engine.stages.normalization.text import clean_text


@pytest.mark.parametrize(
    ("raw", "cleaned"),
    [
        ("eﬃcient­ly", "efficiently"),
        ("well-known", "well-known"),
        ("a \n\t b  ", "a b"),
        ("\uff21\uff22\uff23", "ABC"),  # full-width ABC
        ("already clean", "already clean"),
    ],
)
def test_clean_text(raw: str, cleaned: str) -> None:
    assert clean_text(raw) == cleaned
