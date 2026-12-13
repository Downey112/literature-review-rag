"""Load rows from a literature matrix downloaded from this app earlier.

Lets a student pick up where they left off: the edited CSV/Excel comes back
as matrix rows (the PDFs themselves are not stored). No Streamlit, unit tested.
"""

import io
import re

import pandas as pd

MAX_SAVED_ROWS = 30
_READ_ERROR = (
    "Could not read this file. Download the matrix from this app again and "
    "upload that file."
)


def _normalise_title(value) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _cell_text(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _read_frame(data: bytes, extension: str) -> pd.DataFrame:
    if extension == ".csv":
        try:
            return pd.read_csv(io.BytesIO(data), encoding="utf-8-sig", dtype=str, keep_default_na=False)
        except UnicodeDecodeError:
            return pd.read_csv(io.BytesIO(data), encoding="cp1252", dtype=str, keep_default_na=False)
    return pd.read_excel(
        io.BytesIO(data), sheet_name=0, engine="openpyxl", dtype=str, keep_default_na=False
    )


def rows_from_saved_matrix(
    data: bytes,
    filename: str,
    fields: list[str],
    existing_sources: set,
    existing_titles: set,
    max_rows: int = MAX_SAVED_ROWS,
) -> tuple[list[dict], list[str]]:
    """-> (rows with exactly fields + Source_file, plain-English messages)."""
    extension = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if extension not in {".csv", ".xlsx"}:
        return [], ["Use a CSV or Excel file downloaded from this app."]
    try:
        frame = _read_frame(data, extension)
    except Exception:  # noqa: BLE001 - any parse error gets the same plain message
        return [], [_READ_ERROR]

    columns = {str(column).strip().lower(): column for column in frame.columns}
    title_column = columns.get("title")
    if title_column is None:
        return [], ["This file has no Title column, so it doesn't look like a matrix from this app."]

    field_columns = {field: columns.get(field.strip().lower()) for field in fields}
    source_column = columns.get("source_file")
    sources = set(existing_sources)
    titles = {_normalise_title(title) for title in existing_titles}
    loaded = []
    messages = []
    duplicate_count = 0

    if len(frame) > max_rows:
        messages.append(f"Only the first {max_rows} rows were loaded.")
    for _, source_row in frame.iloc[:max_rows].iterrows():
        title = _cell_text(source_row[title_column])
        if not title:
            continue
        normalised = _normalise_title(title)
        if normalised in titles:
            duplicate_count += 1
            if duplicate_count <= 5:
                messages.append(f'Skipped "{title}": already in the matrix.')
            continue
        titles.add(normalised)

        row = {
            field: _cell_text(source_row[column]) if column is not None else ""
            for field, column in field_columns.items()
        }
        source_file = _cell_text(source_row[source_column]) if source_column is not None else ""
        source_file = source_file or f"saved: {title[:60]}"
        base_source, suffix = source_file, 2
        while source_file in sources:
            source_file = f"{base_source} ({suffix})"
            suffix += 1
        sources.add(source_file)
        row["Source_file"] = source_file
        loaded.append(row)

    if duplicate_count > 5:
        messages.append(f"Skipped {duplicate_count - 5} more duplicate titles.")
    return loaded, messages
