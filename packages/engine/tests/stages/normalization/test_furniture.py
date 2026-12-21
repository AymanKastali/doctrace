import pytest
from docling_core.types.doc import DocItemLabel
from document_builder import TextSpec, build_document

from doctrace_engine.documents import MovedFurniture
from doctrace_engine.stages.normalization.furniture import find_furniture


def _found(pages: list[list[TextSpec]], pages_with_text: int | None = None) -> list[MovedFurniture]:
    document = build_document(pages)
    text_page_count = len(pages) if pages_with_text is None else pages_with_text
    return [finding.furniture for finding in find_furniture(document, text_page_count)]


def test_repeating_header_in_top_band_moved() -> None:
    page = [TextSpec("ACME Report", band="top"), TextSpec("body text")]

    assert _found([page, page, page]) == [
        MovedFurniture(masked_text="acme report", pages=[1, 2, 3], reason="repeating")
    ]


def test_repetition_ignores_digits() -> None:
    pages = [[TextSpec(f"ACME Report {year}", band="bottom")] for year in (2024, 2025, 2026)]

    assert _found(pages) == [
        MovedFurniture(masked_text="acme report #", pages=[1, 2, 3], reason="repeating")
    ]


@pytest.mark.parametrize(
    "page_number", ["Page 2 of 3", "7", "xii", "xl", "xlix", "3 / 40", "page 4"]
)
def test_page_number_in_band_moved(page_number: str) -> None:
    [furniture] = _found([[TextSpec(page_number, band="bottom"), TextSpec("body text")]])

    assert furniture.reason == "page_number"
    assert furniture.pages == [1]


def test_page_numbers_of_all_pages_grouped() -> None:
    pages = [[TextSpec(str(page_no), band="bottom")] for page_no in (1, 2, 3)]

    assert _found(pages) == [MovedFurniture(masked_text="#", pages=[1, 2, 3], reason="page_number")]


def test_repeating_line_in_body_band_kept() -> None:
    page = [TextSpec("ACME Report"), TextSpec("7")]

    assert _found([page, page, page]) == []


def test_line_on_fewer_than_three_pages_kept() -> None:
    page = [TextSpec("ACME Report", band="top")]

    assert _found([page, page]) == []


def test_line_on_less_than_half_of_text_pages_kept() -> None:
    header = TextSpec("ACME Report", band="top")
    pages = [[header]] * 3 + [[TextSpec("body text")]] * 5

    assert _found(pages) == []


def test_share_counts_only_pages_with_text() -> None:
    header = TextSpec("ACME Report", band="top")
    pages = [[header], [header], [header], [TextSpec("body text")], [], []]

    [furniture] = _found(pages, pages_with_text=4)

    assert furniture.pages == [1, 2, 3]


@pytest.mark.parametrize("word", ["Civil", "Mild", "dim", "vivid", "Mix", "CD"])
def test_word_of_roman_letters_in_band_kept(word: str) -> None:
    assert _found([[TextSpec(word, band="top"), TextSpec("body text")]]) == []


def test_text_without_page_position_skipped() -> None:
    document = build_document([[TextSpec("7", band="bottom")]])
    document.add_text(DocItemLabel.TEXT, "page 1")

    [furniture] = [finding.furniture for finding in find_furniture(document, text_page_count=1)]

    assert furniture.pages == [1]
