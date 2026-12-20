import io
import pandas as pd

EXCEL_WIDTHS = {
    "No.": 6,
    "Title": 40,
    "Authors": 28,
    "Year": 8,
    "Journal": 28,
    "Volume": 9,
    "Issue": 8,
    "Pages": 10,
    "DOI": 26,
    "Methodology": 55,
    "Results": 55,
    "Limitations": 55,
    "Research Gap": 55,
    "Source_file": 24,
}

def _literal_cells(writer):
    """Text from PDFs and the LLM must never run as an Excel formula."""
    for sheet in writer.sheets.values():
        for row in sheet.iter_rows():
            for cell in row:
                if cell.data_type == "f":
                    cell.data_type = "s"

def _matrix_to_excel(df, evidence=None):
    """Return the matrix as .xlsx bytes: bold frozen header, wrapped text.
    With evidence rows, a second "Evidence" sheet holds the quotes."""
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Literature matrix")
        sheet = writer.sheets["Literature matrix"]
        sheet.freeze_panes = "A2"
        for cell in sheet[1]:
            cell.font = Font(bold=True)
        for idx, col in enumerate(df.columns, start=1):
            sheet.column_dimensions[get_column_letter(idx)].width = (
                EXCEL_WIDTHS.get(col, 20)
            )
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        if evidence:
            pd.DataFrame(evidence).to_excel(writer, index=False, sheet_name="Evidence")
            ev_sheet = writer.sheets["Evidence"]
            ev_sheet.freeze_panes = "A2"
            for cell in ev_sheet[1]:
                cell.font = Font(bold=True)
            for letter, width in zip("ABCDEF", (6, 36, 14, 55, 70, 7)):
                ev_sheet.column_dimensions[letter].width = width
            for row in ev_sheet.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
        _literal_cells(writer)
    return buffer.getvalue()
