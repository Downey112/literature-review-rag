import io

import pandas as pd

from saved_matrix import rows_from_saved_matrix

FIELDS = ["Title", "Authors", "Year", "Journal", "Volume", "Issue", "Pages", "DOI",
          "Methodology", "Results", "Limitations", "Research Gap"]
APP_EXPORT_HEADER = ("No.,Title,Authors,Year,Journal,Volume,Issue,Pages,DOI,Methodology,"
                     "Results,Limitations,Research Gap,Source_file")
OLD_EXPORT_HEADER = "Title,Authors,Year,Journal,Methodology,Results,Limitations,Research Gap,Source_file"


def test_loads_real_app_export_header():
    data = (APP_EXPORT_HEADER + "\n1,Study A,Author,2024,Journal,2,1,1-5,10/x,Method,Results,"
            "Limitations,Gap,a.pdf\n").encode()
    rows, messages = rows_from_saved_matrix(data, "matrix.csv", FIELDS, set(), set())
    assert messages == []
    assert rows[0]["Title"] == "Study A" and rows[0]["Volume"] == "2"
    assert rows[0]["Source_file"] == "a.pdf"
    assert set(rows[0]) == set(FIELDS + ["Source_file"])


def test_loads_old_export_without_citation_columns():
    data = (OLD_EXPORT_HEADER + "\nStudy B,Author,2023,Journal,Method,Results,Limits,Gap,b.pdf\n").encode()
    rows, _ = rows_from_saved_matrix(data, "old.csv", FIELDS, set(), set())
    assert rows[0]["Title"] == "Study B" and rows[0]["Volume"] == "" and rows[0]["Source_file"] == "b.pdf"


def test_real_downloaded_export_loads():
    import pathlib
    path = pathlib.Path(r"C:\Users\courts\Downloads\literature_matrix (3).csv")
    if not path.exists():
        return
    rows, messages = rows_from_saved_matrix(path.read_bytes(), path.name, FIELDS, set(), set())
    assert len(rows) == 5 and messages == []
    assert rows[2]["Year"] == "2023"


def test_xlsx_first_sheet_loads_from_memory():
    buffer = io.BytesIO()
    pd.DataFrame([{"title": "Excel study", "authors": "A", "year": 2024},
                  {"title": "Blank year study", "authors": "B", "year": None}]).to_excel(buffer, index=False)
    rows, _ = rows_from_saved_matrix(buffer.getvalue(), "matrix.xlsx", FIELDS, set(), set())
    assert rows[0]["Title"] == "Excel study" and rows[0]["Year"] == "2024" and rows[1]["Year"] == ""


def test_csv_year_with_blanks_stays_text():
    rows, _ = rows_from_saved_matrix(b"Title,Year\nA,2024\nB,\n", "m.csv", FIELDS, set(), set())
    assert [r["Year"] for r in rows] == ["2024", ""]


def test_missing_title_column():
    rows, messages = rows_from_saved_matrix(b"Authors,Year\nA,2024\n", "matrix.csv", FIELDS, set(), set())
    assert rows == [] and "no Title column" in messages[0]


def test_duplicate_title_is_skipped_including_existing():
    rows, messages = rows_from_saved_matrix(b"Title\nA study!\nA-study\nOld one\n", "m.csv", FIELDS,
                                            set(), {"oldone"})
    assert [r["Title"] for r in rows] == ["A study!"]
    assert messages == ['Skipped "A-study": already in the matrix.', 'Skipped "Old one": already in the matrix.']


def test_source_clash_gets_suffix():
    rows, _ = rows_from_saved_matrix(b"Title,Source_file\nStudy,a.pdf\n", "m.csv", FIELDS, {"a.pdf"}, set())
    assert rows[0]["Source_file"] == "a.pdf (2)"


def test_missing_source_file_uses_saved_title():
    rows, _ = rows_from_saved_matrix(b"Title\nStudy\n", "m.csv", FIELDS, set(), set())
    assert rows[0]["Source_file"] == "saved: Study"


def test_max_rows_message_and_row_limit():
    rows, messages = rows_from_saved_matrix(b"Title\nA\nB\nC\n", "m.csv", FIELDS, set(), set(), max_rows=2)
    assert [r["Title"] for r in rows] == ["A", "B"]
    assert messages == ["Only the first 2 rows were loaded."]


def test_bad_extension():
    rows, messages = rows_from_saved_matrix(b"data", "matrix.json", FIELDS, set(), set())
    assert rows == [] and messages == ["Use a CSV or Excel file downloaded from this app."]


def test_unreadable_xlsx_returns_student_message():
    rows, messages = rows_from_saved_matrix(b"not an Excel file", "matrix.xlsx", FIELDS, set(), set())
    assert rows == [] and messages[0].startswith("Could not read this file.")


def test_cp1252_csv_fallback():
    rows, _ = rows_from_saved_matrix(b"Title,Authors\nCaf\xe9 study,Andr\xe9\n", "m.csv", FIELDS, set(), set())
    assert rows[0]["Title"] == "Café study" and rows[0]["Authors"] == "André"


def test_non_latin_titles_are_not_duplicates():
    rows, _ = rows_from_saved_matrix("Title\n城市交通\n乡村教育\n".encode("utf-8"), "m.csv", FIELDS, set(), set())
    assert len(rows) == 2


def test_xlsx_zip_bomb_is_refused(monkeypatch):
    import saved_matrix
    buffer = io.BytesIO()
    pd.DataFrame([{"Title": "A"}]).to_excel(buffer, index=False)
    monkeypatch.setattr(saved_matrix, "MAX_XLSX_UNZIPPED_BYTES", 10)
    rows, messages = rows_from_saved_matrix(buffer.getvalue(), "m.xlsx", FIELDS, set(), set())
    assert rows == [] and messages[0].startswith("Could not read this file.")
