"""APA 7th edition references and in-text citations from matrix rows.

Pure functions (no Streamlit), so they can be unit tested. A row is any
mapping with Title, Authors, Year, Journal, Volume, Issue, Pages and DOI.
Missing values are left out, never guessed.
"""

import io
import re
from collections.abc import Mapping, Sequence

import pandas as pd


def _known_value(row: Mapping, field: str) -> str:
    """A matrix value, or '' when it is missing or marked unknown."""
    value = row.get(field)
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    text = str(value).strip()
    lowered = text.lower()
    if not text or lowered == "nan":
        return ""
    if lowered.startswith(("unknown", "not stated")):
        return ""
    if lowered in ("n/a", "na", "none", "-"):
        return ""
    return text


def _split_authors(authors: str):
    """'Last, F.; Last, F.' or 'F. Last, F. Last and F. Last' -> names."""
    authors = str(authors or "").strip()
    if not authors:
        return []
    if ";" in authors:
        return [part.strip() for part in authors.split(";") if part.strip()]

    names = []
    for part in re.split(r"\s+and\s+|,\s*", authors):
        part = part.strip()
        # "Vaswani, A." splits into "Vaswani" + "A."; glue initials back on.
        if names and re.fullmatch(r"(?:[A-Z]\.?[\s-]*)+", part):
            names[-1] = f"{names[-1]}, {part}"
        elif part:
            names.append(part)
    return names


_HONORIFIC = re.compile(r"^(?:(?:Assoc\.?\s+)?Prof\.?|Dr\.?|Ir\.?|Ts\.?)\s+", re.I)
_LETTERS = r"[A-Za-zÀ-ÖØ-öø-ÿ]+"


def _initials(token: str) -> list[str]:
    if "-" in token:
        parts = [p for p in token.split("-") if p]
        return ["-".join(f"{p[0].upper()}." for p in parts)] if parts else []
    return [f"{word[0].upper()}." for word in re.findall(_LETTERS, token)]


def _apa_author(name: str) -> str:
    """'Victor Chang' or 'Chang, Victor' -> 'Chang, V.'."""
    name = str(name or "").strip()
    while _HONORIFIC.match(name):
        name = _HONORIFIC.sub("", name, count=1).strip()
    if not name:
        return ""

    if "," in name:
        surname, given = (part.strip() for part in name.split(",", 1))
        initials = [
            i
            for token in re.findall(rf"{_LETTERS}(?:-{_LETTERS})*", given)
            for i in _initials(token)
        ]
        return f"{surname}, {' '.join(initials)}" if initials else surname

    parts = name.split()
    if len(parts) == 1:
        return name
    initials = [i for token in parts[:-1] for i in _initials(token)]
    return f"{parts[-1]}, {' '.join(initials)}" if initials else parts[-1]


def _apa_author_list(authors: str) -> str:
    names = [
        formatted
        for name in _split_authors(authors)
        if (formatted := _apa_author(name))
    ]
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]}, & {names[1]}"
    if len(names) <= 20:
        return ", ".join(names[:-1]) + f", & {names[-1]}"
    return ", ".join(names[:19]) + ", . . . " + names[-1]


def normalise_doi(value) -> str:
    """'https://doi.org/10.1/x' or 'doi:10.1/x' -> '10.1/x'."""
    text = str(value or "").strip()
    text = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", text, flags=re.I)
    text = re.sub(r"^doi:\s*", "", text, flags=re.I)
    return text.strip().rstrip(".,;]")


_normalise_doi = normalise_doi


def _year(row: Mapping) -> str:
    match = re.search(r"\b(18|19|20|21)\d{2}\b", _known_value(row, "Year"))
    return match.group(0) if match else ""


def _surname(row: Mapping) -> str:
    names = _split_authors(_known_value(row, "Authors"))
    formatted = _apa_author(names[0]) if names else ""
    return formatted.split(",", 1)[0].strip()


def _pages(row: Mapping) -> str:
    text = _known_value(row, "Pages")
    return re.sub(r"\s*[-–—]\s*", "–", text) if text else ""


_JOURNAL_TAIL = re.compile(
    r"^(?P<name>.+?)\s*,\s*(?P<rest>(?:vol(?:ume)?\.?\s*\d|\d+\s*\().*)$", re.I
)


def _split_journal(journal: str) -> tuple[str, str, str, str]:
    """'J. Name, Vol. 4 No. 2, pp. 1-22, Publisher' -> (name, '4', '2', '1-22').

    Older rows (and some LLM replies) pack the publication details into the
    Journal cell. Anything after them, such as a publisher, is dropped.
    """
    match = _JOURNAL_TAIL.match(journal)
    if not match:
        return journal, "", "", ""
    rest = match.group("rest")
    volume = re.search(r"vol(?:ume)?\.?\s*(\d+)", rest, re.I) or re.match(r"(\d+)\s*\(", rest)
    issue = re.search(r"(?:\bno\.?|\bissue|\bnumber)\s*(\d+)", rest, re.I) or re.search(
        r"\((\d+)\)", rest
    )
    pages = re.search(r"\bpp?\.?\s*(\d+\s*[-–—]\s*\d+)", rest, re.I) or re.search(
        r"\)\s*,\s*(\d+\s*[-–—]\s*\d+)", rest
    )
    return (
        match.group("name").strip(),
        volume.group(1) if volume else "",
        issue.group(1) if issue else "",
        pages.group(1) if pages else "",
    )


def _with_terminal_period(text: str) -> str:
    text = text.rstrip()
    return text if text.endswith((".", "?", "!")) else text + "."


def _apa_segments(row: Mapping) -> list[tuple[str, bool]]:
    """One APA 7 reference as (text, italic) pieces."""
    authors = _apa_author_list(_known_value(row, "Authors"))
    year = _year(row) or "n.d."
    title = _known_value(row, "Title") or "[Untitled]"
    journal = _known_value(row, "Journal")
    volume = _known_value(row, "Volume")
    issue = _known_value(row, "Issue")
    pages = _pages(row)
    doi = normalise_doi(_known_value(row, "DOI"))
    if journal and not (volume or issue or pages):
        journal, volume, issue, pages = _split_journal(journal)
        pages = _pages({"Pages": pages})

    segments = []
    if journal:
        if authors:
            segments.append((f"{authors} ({year}). ", False))
            segments.append((_with_terminal_period(title) + " ", False))
        else:
            # No author: the title moves to the author position.
            segments.append((_with_terminal_period(title) + f" ({year}). ", False))
        segments.append((journal, True))
        if volume:
            segments.append((", ", False))
            segments.append((volume, True))
            if issue:
                segments.append((f"({issue})", False))
        elif issue:
            segments.append((f", ({issue})", False))
        if pages:
            segments.append((f", {pages}", False))
        segments.append((".", False))
    else:
        # Standalone work: italic title, full stop outside the italics.
        title = title.rstrip()
        stop = "" if title.endswith((".", "?", "!")) else "."
        if authors:
            segments.append((f"{authors} ({year}). ", False))
            segments.append((title, True))
            segments.append((stop, False))
        else:
            segments.append((title, True))
            segments.append((f"{stop} ({year}).", False))

    if doi:
        segments.append((f" https://doi.org/{doi}", False))
    return [(text, italic) for text, italic in segments if text]


def _apa_reference(row: Mapping) -> str:
    """Markdown version, italics as *...*."""
    return "".join(f"*{t}*" if italic else t for t, italic in _apa_segments(row))


def _plain_apa_reference(row: Mapping) -> str:
    return "".join(text for text, _ in _apa_segments(row))


def _apa_in_text(row: Mapping) -> str:
    """Parenthetical citation: (Chang, 2024), (Chang & Hall, 2024), (Chang et al., 2024)."""
    names = _split_authors(_known_value(row, "Authors"))
    year = _year(row) or "n.d."
    surnames = [s for s in (_apa_author(n).split(",", 1)[0].strip() for n in names) if s]
    if len(surnames) == 1:
        return f"({surnames[0]}, {year})"
    if len(surnames) == 2:
        return f"({surnames[0]} & {surnames[1]}, {year})"
    if surnames:
        return f"({surnames[0]} et al., {year})"

    words = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*", _known_value(row, "Title"))
    few_words = " ".join(words[:4]) or "Untitled"
    return f"(“{few_words},” {year})"


def _apa_sort_key(row: Mapping):
    surname = _surname(row).lower()
    # No author: APA files the entry under its title.
    return (surname or _known_value(row, "Title").lower(), _year(row),
            _known_value(row, "Title").lower())


def _apa_sorted_rows(rows: Sequence[Mapping]):
    return sorted(rows, key=_apa_sort_key)


def _apa_to_docx(rows) -> bytes:
    """Reference list in Word: hanging indent 0.5 in, double spaced, TNR 12."""
    from docx import Document
    from docx.enum.text import WD_LINE_SPACING
    from docx.shared import Inches, Pt

    document = Document()
    heading = document.add_heading("References", level=1)
    for run in heading.runs:
        run.font.name = "Times New Roman"
        run.font.size = Pt(12)

    for row in _apa_sorted_rows(list(rows)):
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.left_indent = Inches(0.5)
        paragraph.paragraph_format.first_line_indent = Inches(-0.5)
        paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.DOUBLE
        for text, italic in _apa_segments(row):
            run = paragraph.add_run(text)
            run.font.name = "Times New Roman"
            run.font.size = Pt(12)
            run.italic = italic

    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()
