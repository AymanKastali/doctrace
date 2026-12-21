"""Finds page furniture Docling's layout model left in the body: running lines and page numbers.

Only lines in the top or bottom band of a page are candidates. A band line is furniture when
its whole text is a page number, or when it repeats (digits masked) on enough pages with text.
"""

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from docling_core.types.doc import TextItem

from doctrace_engine.documents import FurnitureReason, MovedFurniture

if TYPE_CHECKING:
    from docling_core.types.doc import DoclingDocument, ProvenanceItem

PAGE_BAND_FRACTION = 0.10
MIN_REPEAT_PAGE_SHARE = 0.5
MIN_REPEAT_PAGES = 3

# Front-matter numbering (i to lxxxix): well-formed and without m, d or c, so words of numeral
# letters ("civil", "mix", "CD") are not page numbers.
ROMAN_PAGE_NUMERAL = r"(?=[lxvi])(xl|l?x{0,3})(ix|iv|v?i{0,3})"
PAGE_NUMBER = re.compile(rf"(page\s+)?(\d+|{ROMAN_PAGE_NUMERAL})(\s*(/|of)\s*\d+)?", re.IGNORECASE)
DIGIT_RUN = re.compile(r"\d+")

type Band = Literal["top", "bottom"]


@dataclass(frozen=True)
class FurnitureFinding:
    """Body items that are furniture, and how the report describes them."""

    items: list[TextItem]
    furniture: MovedFurniture


def find_furniture(document: DoclingDocument, text_page_count: int) -> list[FurnitureFinding]:
    """Band lines to move out of the body; `text_page_count` counts pages that have text."""
    band_lines = _band_lines(document)
    page_number_lines = [line for line in band_lines if line.is_page_number]
    repeat_candidate_lines = [line for line in band_lines if not line.is_page_number]
    page_number_findings = _group_into_findings(page_number_lines, "page_number")
    repeating_findings = [
        finding
        for finding in _group_into_findings(repeat_candidate_lines, "repeating")
        if _repeats_often_enough(finding, text_page_count)
    ]
    return page_number_findings + repeating_findings


@dataclass(frozen=True)
class _BandLine:
    item: TextItem
    band: Band
    page_no: int

    @property
    def is_page_number(self) -> bool:
        return PAGE_NUMBER.fullmatch(self.item.text) is not None

    @property
    def repetition_key(self) -> str:
        return DIGIT_RUN.sub("#", self.item.text.lower())


def _band_lines(document: DoclingDocument) -> list[_BandLine]:
    lines = []
    for item, _level in document.iterate_items():
        if not isinstance(item, TextItem):
            continue
        has_placed_text = bool(item.prov) and bool(item.text)
        if not has_placed_text:
            continue
        provenance = item.prov[0]
        band = _band_of(document, provenance)
        if band is not None:
            lines.append(_BandLine(item=item, band=band, page_no=provenance.page_no))
    return lines


def _band_of(document: DoclingDocument, provenance: ProvenanceItem) -> Band | None:
    page_height = document.pages[provenance.page_no].size.height
    box = provenance.bbox.to_top_left_origin(page_height)
    band_height = page_height * PAGE_BAND_FRACTION
    is_in_top_band = box.b <= band_height
    is_in_bottom_band = box.t >= page_height - band_height
    if is_in_top_band:
        return "top"
    if is_in_bottom_band:
        return "bottom"
    return None


def _group_into_findings(lines: list[_BandLine], reason: FurnitureReason) -> list[FurnitureFinding]:
    """One finding per band and repetition key, in first-seen order."""
    lines_by_key: defaultdict[tuple[Band, str], list[_BandLine]] = defaultdict(list)
    for line in lines:
        lines_by_key[line.band, line.repetition_key].append(line)
    return [_finding_from(grouped_lines, reason) for grouped_lines in lines_by_key.values()]


def _finding_from(grouped_lines: list[_BandLine], reason: FurnitureReason) -> FurnitureFinding:
    """Lines sharing one band and repetition key, as a single finding."""
    pages = sorted({line.page_no for line in grouped_lines})
    masked_text = grouped_lines[0].repetition_key
    return FurnitureFinding(
        items=[line.item for line in grouped_lines],
        furniture=MovedFurniture(masked_text=masked_text, pages=pages, reason=reason),
    )


def _repeats_often_enough(finding: FurnitureFinding, text_page_count: int) -> bool:
    repeated_page_count = len(finding.furniture.pages)
    is_on_enough_pages = repeated_page_count >= MIN_REPEAT_PAGES
    is_on_enough_share = repeated_page_count >= MIN_REPEAT_PAGE_SHARE * text_page_count
    return is_on_enough_pages and is_on_enough_share
