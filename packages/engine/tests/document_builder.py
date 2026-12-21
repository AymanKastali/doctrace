"""Builds small `DoclingDocument`s in code, shaped like Docling's PDF output."""

from dataclasses import dataclass
from typing import Literal

from docling_core.types.doc import (
    BoundingBox,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
)
from docling_core.types.doc.document import ContentLayer

PAGE_WIDTH = 600.0
# Docling's PDF pipeline puts page headers and footers in the furniture layer.
FURNITURE_LABELS = {DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER}

type Band = Literal["top", "body", "bottom"]


@dataclass(frozen=True)
class TextSpec:
    text: str
    label: DocItemLabel = DocItemLabel.TEXT
    band: Band = "body"
    level: int = 1


def build_document(pages: list[list[TextSpec]], page_height: float = 800.0) -> DoclingDocument:
    """One page per entry, items in order, each bbox in its band (bottom-left origin)."""
    document = DoclingDocument(name="test")
    for page_no, specs in enumerate(pages, start=1):
        document.add_page(page_no=page_no, size=Size(width=PAGE_WIDTH, height=page_height))
        for spec in specs:
            prov = ProvenanceItem(
                page_no=page_no,
                bbox=_band_bbox(spec.band, page_height),
                charspan=(0, len(spec.text)),
            )
            if spec.label is DocItemLabel.SECTION_HEADER:
                document.add_heading(spec.text, level=spec.level, prov=prov)
            else:
                layer = ContentLayer.FURNITURE if spec.label in FURNITURE_LABELS else None
                document.add_text(spec.label, spec.text, prov=prov, content_layer=layer)
    return document


def _band_bbox(band: Band, page_height: float) -> BoundingBox:
    band_height = page_height * 0.04
    top_by_band = {
        "top": page_height - 2,
        "body": page_height / 2,
        "bottom": band_height + 2,
    }
    top = top_by_band[band]
    return BoundingBox(
        l=50, t=top, r=PAGE_WIDTH - 50, b=top - band_height, coord_origin=CoordOrigin.BOTTOMLEFT
    )
