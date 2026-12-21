"""Writes the PDF fixtures next to this script.

Run: uv run python packages/engine/tests/fixtures/make_fixtures.py
Needs the DejaVu Sans fonts (Debian/Ubuntu: fonts-dejavu-core) for the `ﬃ` ligature glyph.
"""

from pathlib import Path

from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

FIXTURES = Path(__file__).parent
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
PAGE_WIDTH, PAGE_HEIGHT = A4
LEFT = 72
PAGE_COUNT = 3
BODY_SIZE = 11
LINE_HEIGHT = 15

PAGE_ONE_LINES = [
    "This report describes how the archive team processed every docu-",
    "ment received during the year, with an eﬃcient and reliable workflow",
    "that keeps each record traceable from intake to long-term storage.",
]
PAGE_TWO_LINES = [
    "Processing times fell by a third compared with the previous year,",
    "while the share of records needing manual review stayed below five",
    "percent across all departments.",
]
TABLE_ROWS = [["Metric", "2025", "2026"], ["Revenue", "120", "150"], ["Costs", "80", "90"]]


def main() -> None:
    pdfmetrics.registerFont(TTFont("DejaVu", FONT_DIR / "DejaVuSans.ttf"))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", FONT_DIR / "DejaVuSans-Bold.ttf"))
    write_text_pdf(FIXTURES / "text.pdf")
    write_scanned_pdf(FIXTURES / "scanned.pdf")


def write_text_pdf(path: Path) -> None:
    canvas = Canvas(str(path), pagesize=A4, invariant=True)
    y = _start_page(canvas, 1)
    y = _heading(canvas, "1 Introduction", 18, y)
    y = _heading(canvas, "1.1 Scope", 14, y)
    _paragraph(canvas, PAGE_ONE_LINES, y)
    canvas.showPage()
    y = _start_page(canvas, 2)
    y = _heading(canvas, "2 Results", 18, y)
    _paragraph(canvas, PAGE_TWO_LINES, y)
    canvas.showPage()
    y = _start_page(canvas, 3)
    y = _heading(canvas, "3 Figures", 18, y)
    y = _paragraph(canvas, ["The table below summarises the figures, in thousands."], y)
    _table(canvas, TABLE_ROWS, y - 10)
    canvas.showPage()
    canvas.save()


def _start_page(canvas: Canvas, page_no: int) -> float:
    canvas.setFont("DejaVu", 9)
    canvas.drawString(LEFT, PAGE_HEIGHT - 40, "ACME Annual Report")
    canvas.drawCentredString(PAGE_WIDTH / 2, 30, f"Page {page_no} of {PAGE_COUNT}")
    return PAGE_HEIGHT - 110


def _heading(canvas: Canvas, text: str, size: int, y: float) -> float:
    canvas.setFont("DejaVu-Bold", size)
    canvas.drawString(LEFT, y, text)
    return y - size * 2


def _paragraph(canvas: Canvas, lines: list[str], y: float) -> float:
    canvas.setFont("DejaVu", BODY_SIZE)
    for line in lines:
        canvas.drawString(LEFT, y, line)
        y -= LINE_HEIGHT
    return y - LINE_HEIGHT


def _table(canvas: Canvas, rows: list[list[str]], top: float) -> None:
    column_width, row_height = 120, 22
    canvas.setFont("DejaVu", BODY_SIZE)
    for row_index, row in enumerate(rows):
        row_top = top - row_index * row_height
        for column_index, cell in enumerate(row):
            x = LEFT + column_index * column_width
            canvas.rect(x, row_top - row_height, column_width, row_height)
            canvas.drawString(x + 6, row_top - 15, cell)


def write_scanned_pdf(path: Path) -> None:
    """One page that is only a raster image of text: no text layer."""
    image = Image.new("RGB", (1240, 1754), "white")
    draw = ImageDraw.Draw(image)
    draw.text((120, 200), "This page is a scanned image of text.", fill="black", font_size=40)
    canvas = Canvas(str(path), pagesize=A4, invariant=True)
    canvas.drawImage(ImageReader(image), 0, 0, PAGE_WIDTH, PAGE_HEIGHT)
    canvas.showPage()
    canvas.save()


if __name__ == "__main__":
    main()
