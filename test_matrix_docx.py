"""Tests for the matrix as a Word table (matrix_docx.py)."""

import io

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn

from matrix_docx import MAX_TEXT_COLUMNS, matrix_to_docx

FIXED = ["Methodology", "Results", "Limitations", "Research Gap"]
ROW = {
    "Title": "Sleep and exam scores", "Authors": "Aina Rahman, Wei Chong, Siti Omar", "Year": "2024",
    "Methodology": "We surveyed 120 students (p. 1).", "Results": "Scores rose\x0b by 8 points (p. 2).",
    "Limitations": "“Our sample covers two universities” (p. 2).", "Research Gap": float("nan"),
}


def opened(rows, columns):
    return Document(io.BytesIO(matrix_to_docx(rows, columns)))


def texts(table, row):
    return [cell.text.replace("\u00a0", " ") for cell in table.rows[row].cells]


def test_one_landscape_table_with_a_repeated_heading_row():
    document = opened([ROW, {**ROW, "Title": "Another"}], FIXED)
    section = document.sections[0]
    assert section.orientation == WD_ORIENT.LANDSCAPE and section.page_width > section.page_height
    (table,) = document.tables
    assert texts(table, 0) == ["No.", "Author (year)", "Title", *FIXED]
    assert table.rows[0]._tr.trPr.find(qn("w:tblHeader")) is not None
    assert len(table.rows) == 3


def test_a_row_reads_like_a_thesis_table():
    (table,) = opened([ROW], FIXED).tables
    assert texts(table, 1) == [
        "1", "Rahman et al., 2024", "Sleep and exam scores", "We surveyed 120 students (p. 1).",
        "Scores rose by 8 points (p. 2).", "“Our sample covers two universities” (p. 2).", "",
    ]


def test_the_table_fits_the_page():
    document = opened([ROW], FIXED)
    section = document.sections[0]
    room = section.page_width - section.left_margin - section.right_margin
    assert sum(cell.width for cell in document.tables[0].rows[1].cells) <= room + 100


def test_many_columns_become_two_readable_tables():
    own = ["Theory", "Variables", "Sample", "Country"]
    first, second = opened([{**ROW, "Country": "Malaysia"}], [*FIXED, *own]).tables
    assert len(first.columns) == 3 + MAX_TEXT_COLUMNS
    assert texts(second, 0) == ["No.", "Author (year)", "Title", "Variables", "Sample", "Country"]
    assert texts(second, 1)[-1] == "Malaysia"


def test_missing_details_do_not_break_it():
    (table,) = opened([{"Title": "unknown", "Authors": "unknown", "Year": "unknown"}], FIXED).tables
    assert texts(table, 1)[0] == "1" and "unknown" not in texts(table, 1)[2]
