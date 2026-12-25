"""
matrix_docx.py
--------------
The literature matrix as a Word table, ready for a thesis: landscape A4, small
type, the heading row repeated on every page. With many columns it becomes two or
more tables, because ten narrow columns on one page can't be read.
"""

import io
import re

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from apa import _apa_in_text, _known_value

PAGE_WIDTH, PAGE_HEIGHT, MARGIN = 29.7, 21.0, 1.5  # cm, A4 on its side
MAX_TEXT_COLUMNS = 5  # per table, next to No., Author and Title
NARROW = {"No.": 1.0, "Author (year)": 2.7, "Title": 3.8}
NOTE = (
    "Numbers such as (p. 5) are pages of the PDF and may differ from the numbers "
    "printed in the journal. Sentences in “quotation marks” are the paper's own "
    "words. Check every statement against the paper before you cite it."
)


def _plain(value) -> str:
    """Text Word accepts: no control characters, empty for missing values."""
    text = "" if value is None or value != value else str(value)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]", "", text).strip()
    return re.sub(r"\((pp?\.) ", "(\\1\u00a0", text)  # "(p. 5)" stays on one line


def _write(cell, text: str, bold: bool = False) -> None:
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run(text)
    run.font.size = Pt(8.5)
    run.bold = bold


def _shade(cell, colour: str) -> None:
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:fill"), colour)
    cell._tc.get_or_add_tcPr().append(shading)


def _mark(row, tag: str) -> None:
    """w:tblHeader repeats a row on every page; w:cantSplit keeps it together."""
    row._tr.get_or_add_trPr().append(OxmlElement(tag))


def _first_columns(row: dict, number: int) -> list[str]:
    author = _plain(_apa_in_text(row)).strip("()")
    return [str(number), author, _plain(_known_value(row, "Title"))]


def matrix_to_docx(rows: list[dict], text_columns: list[str]) -> bytes:
    """rows are the matrix rows in order; text_columns the ones to print."""
    document = Document()
    section = document.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = Cm(PAGE_WIDTH), Cm(PAGE_HEIGHT)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(section, side, Cm(MARGIN))
    heading = document.add_heading("Literature review matrix", level=1)
    for run in heading.runs:
        run.font.color.rgb = RGBColor(0, 0, 0)

    parts = [
        text_columns[start : start + MAX_TEXT_COLUMNS]
        for start in range(0, len(text_columns), MAX_TEXT_COLUMNS)
    ] or [[]]
    for part_number, part in enumerate(parts, start=1):
        if len(parts) > 1:
            document.add_paragraph(f"Part {part_number} of {len(parts)}")
        titles = [*NARROW, *part]
        left = PAGE_WIDTH - 2 * MARGIN - sum(NARROW.values())
        widths = [*NARROW.values(), *[left / max(len(part), 1)] * len(part)]
        table = document.add_table(rows=1, cols=len(titles))
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        for cell, title in zip(table.rows[0].cells, titles):
            _write(cell, _plain(title), bold=True)
            _shade(cell, "E7E6E1")
        _mark(table.rows[0], "w:tblHeader")
        for number, row in enumerate(rows, start=1):
            cells = table.add_row().cells
            texts = [*_first_columns(row, number), *(_plain(row.get(c)) for c in part)]
            for cell, text in zip(cells, texts):
                _write(cell, text)
        for row in table.rows:
            for cell, width in zip(row.cells, widths):
                cell.width = Cm(width)
        document.add_paragraph()
    note = document.add_paragraph().add_run(NOTE)
    note.italic = True
    note.font.size = Pt(8.5)

    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()
