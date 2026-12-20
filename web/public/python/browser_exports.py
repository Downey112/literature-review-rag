import io
import re
from datetime import date
import pandas as pd
from apa import _known_value, _split_authors
from app_helpers import SUMMARY_FIELDS
from build_helpers import normalise_doi
from matrix_exports import _literal_cells

def _split_table_row(line: str):
    cells = re.split(r"(?<!\\)\|", line.strip().strip("|"))
    return [_plain_cell(c) for c in cells]

def _plain_cell(text: str) -> str:
    text = re.sub(r"<br\s*/?>", "\n", text.replace("\\|", "|"), flags=re.I)
    text = re.sub(r"(\*\*|__)(.+?)\1", r"\2", text)
    return text.strip()

def _markdown_table_parts(markdown: str):
    """Split LLM Markdown into (first table as DataFrame, other lines).
    Returns (None, lines) when there is no usable table."""
    lines = markdown.splitlines()
    for start in range(len(lines) - 1):
        if lines[start].strip().startswith("|") and re.fullmatch(
            r"\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?", lines[start + 1].strip()
        ):
            end = start + 2
            while end < len(lines) and lines[end].strip().startswith("|"):
                end += 1
            header = _split_table_row(lines[start])
            header = [h or f"Column {i + 1}" for i, h in enumerate(header)]
            rows = []
            for line in lines[start + 2 : end]:
                cells = _split_table_row(line)
                cells = (cells + [""] * len(header))[: len(header)]
                rows.append(cells)
            if not rows:
                break
            # Duplicate headers (two papers with one short title) must stay apart.
            seen = {}
            for i, h in enumerate(header):
                seen[h] = seen.get(h, 0) + 1
                if seen[h] > 1:
                    header[i] = f"{h} ({seen[h]})"
            return pd.DataFrame(rows, columns=header), lines[:start] + lines[end:]
    return None, lines

def _comparison_to_excel(markdown: str):
    """Comparison table on one sheet, similarities/differences on another.
    Returns None when the answer has no table."""
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter

    table, rest = _markdown_table_parts(markdown)
    if table is None:
        return None
    notes = [_plain_cell(re.sub(r"^\s*(#+|[-*])\s*", "", line)) for line in rest]
    notes = pd.DataFrame({"Notes": [n for n in notes if n]})
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        table.to_excel(writer, index=False, sheet_name="Comparison")
        sheet = writer.sheets["Comparison"]
        sheet.freeze_panes = "B2"
        for cell in sheet[1]:
            cell.font = Font(bold=True)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        for idx in range(1, len(table.columns) + 1):
            sheet.column_dimensions[get_column_letter(idx)].width = 18 if idx == 1 else 40
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            row[0].font = Font(bold=True)
        if not notes.empty:
            notes.to_excel(writer, index=False, sheet_name="Notes")
            notes_sheet = writer.sheets["Notes"]
            notes_sheet.column_dimensions["A"].width = 110
            notes_sheet["A1"].font = Font(bold=True)
            for row in notes_sheet.iter_rows(min_row=2):
                row[0].alignment = Alignment(wrap_text=True, vertical="top")
        _literal_cells(writer)
    return buffer.getvalue()

def _markdown_to_docx(markdown: str, title: str | None = None) -> bytes:
    """Markdown notes (headings, lists, tables, bold/italic) as a Word file."""
    import io
    import re

    from docx import Document as DocxDocument

    document = DocxDocument()
    if title:
        document.core_properties.title = title

    # Underscore emphasis only at word edges, so file names like
    # my_paper_v2.pdf stay intact.
    inline_token = re.compile(
        r"\\\$|\*\*(.+?)\*\*|(?<!\w)__(.+?)__(?!\w)|`([^`]+)`|"
        r"\*([^*\s][^*]*)\*|(?<!\w)_([^_]+)_(?!\w)|\$([^$]+)\$"
    )

    def add_inline(paragraph, text):
        text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
        position = 0
        for match in inline_token.finditer(text):
            if match.start() > position:
                paragraph.add_run(text[position : match.start()])
            if match.group(0) == "\\$":
                paragraph.add_run("$")
            elif match.group(1) is not None or match.group(2) is not None:
                paragraph.add_run(match.group(1) or match.group(2)).bold = True
            elif match.group(3) is not None:
                paragraph.add_run(match.group(3))
            elif match.group(4) is not None or match.group(5) is not None:
                paragraph.add_run(match.group(4) or match.group(5)).italic = True
            else:
                paragraph.add_run(match.group(6))
            position = match.end()
        if position < len(text):
            paragraph.add_run(text[position:])

    def split_row(line):
        content = line.strip().strip("|").replace("\\|", "\0")
        return [cell.replace("\0", "|").strip() for cell in content.split("|")]

    def is_table_separator(line):
        cells = split_row(line)
        return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c) for c in cells)

    lines = markdown.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped:
            index += 1
            continue

        if (
            stripped.startswith("|")
            and index + 1 < len(lines)
            and lines[index + 1].strip().startswith("|")
            and is_table_separator(lines[index + 1])
        ):
            table_lines = [line]
            index += 2
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index])
                index += 1
            rows = [split_row(row) for row in table_lines]
            width = max(len(row) for row in rows)
            rows = [row + [""] * (width - len(row)) for row in rows]
            table = document.add_table(rows=len(rows), cols=width)
            table.style = "Table Grid"
            for row_index, values in enumerate(rows):
                for column_index, value in enumerate(values):
                    paragraph = table.cell(row_index, column_index).paragraphs[0]
                    add_inline(paragraph, value)
                    if row_index == 0:
                        for run in paragraph.runs:
                            run.bold = True
            continue

        heading = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", stripped)
        bullet = re.match(r"^[-*]\s+(.+)$", stripped)
        numbered = re.match(r"^\d+\.\s+(.+)$", stripped)
        if heading:
            paragraph = document.add_heading(level=min(len(heading.group(1)), 4))
            add_inline(paragraph, heading.group(2))
        elif bullet:
            add_inline(document.add_paragraph(style="List Bullet"), bullet.group(1))
        elif numbered:
            add_inline(document.add_paragraph(style="List Number"), numbered.group(1))
        else:
            add_inline(document.add_paragraph(), stripped)
        index += 1

    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()

def _paper_list(df) -> str:
    """One line per paper (title, year, file) for the chat prompt."""
    if df.empty:
        return "- (none)"
    lines = []
    for number, (_, paper) in enumerate(df.iterrows(), start=1):
        title = str(paper.get("Title", "unknown"))
        year = str(paper.get("Year", ""))
        source = str(paper.get("Source_file", ""))
        lines.append(f"{number}. {title} ({year}) [{source}]")
    return "\n".join(lines)

def _chat_to_markdown(messages, paper_list) -> str:
    """This session's questions and answers as Markdown (saved as .docx)."""
    lines = [
        "# Paper Q&A notes",
        "",
        f"Date: {date.today().isoformat()}",
        "",
        "## Papers",
        paper_list or "- (none)",
    ]
    for message in messages:
        content = str(message.get("content", ""))
        if message.get("role") == "user":
            lines.extend(["", f"## Q: {content}"])
            continue
        lines.extend(["", content])
        evidence = message.get("evidence", [])
        sources = message.get("sources", [])
        if evidence or sources:
            lines.extend(["", "Sources:"])
        if evidence:
            for passage in evidence:
                page = passage.get("page")
                suffix = f", p. {page}" if page is not None else ""
                lines.append(f"- {passage.get('source', '')}{suffix}")
        else:
            lines.extend(f"- {source}" for source in sources)
    return "\n".join(lines).rstrip() + "\n"

def _paper_summaries(df) -> str:
    """Matrix fields per paper, so the chat can compare every paper."""
    if df.empty:
        return "(none)"
    blocks = []
    for number, (_, paper) in enumerate(df.iterrows(), start=1):
        lines = [
            f"[S{number}] {number}. [{paper.get('Source_file', '')}] "
            f"{paper.get('Title', 'unknown')} ({paper.get('Year', '')})"
        ]
        for field in SUMMARY_FIELDS:
            value = paper.get(field)
            if value is not None and not pd.isna(value):
                lines.append(f"{field}: {value}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)

BIBTEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}

def _ascii_letters(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.encode("ascii", "ignore").decode().lower())

def _bibtex_key(names, year, title, row_number) -> str:
    first = names[0] if names else ""
    surname = first.split(",", 1)[0] if "," in first else (first.split() or [""])[-1]
    title_word = next(
        (w for w in (_ascii_letters(t) for t in title.split()) if w), ""
    )
    year_digits = re.sub(r"\D", "", year)[:4]
    key = f"{_ascii_letters(surname)}{year_digits}{title_word}"
    return key if _ascii_letters(surname) and year_digits else f"paper{row_number}"

def _matrix_to_bibtex(df) -> str:
    """One BibTeX entry per paper from its title, authors, year and journal
    details (volume, issue, pages, DOI).

    Missing or 'unknown' values are left out, never guessed.
    """
    entries = []
    used_keys = {}
    for row_number, (_, row) in enumerate(df.iterrows(), start=1):
        title = _known_value(row, "Title")
        names = _split_authors(_known_value(row, "Authors"))
        year = _known_value(row, "Year")
        journal = _known_value(row, "Journal")

        key = _bibtex_key(names, year, title, row_number)
        count = used_keys.get(key, 0)
        used_keys[key] = count + 1
        if count:
            key += chr(ord("a") + (count - 1) % 26)

        fields = [
            ("title", title),
            ("author", " and ".join(names)),
            ("year", year),
            ("journal", journal),
            ("volume", _known_value(row, "Volume")),
            ("number", _known_value(row, "Issue")),
            ("pages", re.sub(r"\s*[-–—]+\s*", "--", _known_value(row, "Pages"))),
            ("doi", normalise_doi(_known_value(row, "DOI"))),
        ]
        body = [
            f"  {name} = {{{''.join(BIBTEX_ESCAPES.get(c, c) for c in value)}}}"
            for name, value in fields
            if value
        ]
        if not body:
            source = _known_value(row, "Source_file") or f"paper {row_number}"
            note = "".join(BIBTEX_ESCAPES.get(c, c) for c in f"Details missing, check {source}")
            body = [f"  note = {{{note}}}"]
        entry_type = "article" if journal else "misc"
        entries.append(f"@{entry_type}{{{key},\n" + ",\n".join(body) + "\n}")
    return "\n\n".join(entries) + "\n"
