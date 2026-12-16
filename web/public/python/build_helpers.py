import json
import re
from build_constants import EXTRACTION_PROMPT
from grounding import NOT_STATED, verify_extraction

CHUNK_SIZE = 1000

CHUNK_OVERLAP = 200

HEAD_CHARS = 16000

TAIL_CHARS = 16000

OMITTED_MARKER = "\n\n[... part of the paper omitted ...]\n\n"

MIDDLE_CHARS = 8000

MIDDLE_WINDOW = 1200

PAGE_MARKER = "[Page {n}]"

PAGE_MARKER_RE = re.compile(r"^\[Page \d+\]$", re.MULTILINE)

PAGE_CITATION_RE = re.compile(
    r"\((?:(?:pp?|pages?)\.?)\s*\d+(?:\s*[-–—]\s*\d+|\s*,\s*\d+)*\)"
)

LIMITATION_WORDS = re.compile(
    r"limitation|future (?:work|research|stud)|further (?:work|research|stud)"
    r"|shortcoming|drawback",
    re.IGNORECASE,
)

REFERENCES_HEADING = re.compile(
    r"^\s*(?:\d+\.?\s*)?(?:references|bibliography|reference list)\s*$",
    re.IGNORECASE | re.MULTILINE,
)

def paper_text_with_pages(page_texts: list[tuple[int, str]]) -> str:
    """Join page text, each page headed by its 1-based PDF page marker."""
    return "\n\n".join(
        f"{PAGE_MARKER.format(n=page_number)}\n{text}"
        for page_number, text in page_texts
    )

def _carry_page_marker(part: str, start: int, full_text: str) -> str:
    """Keep the source page visible when a selected slice starts mid-page."""
    if re.match(r"\s*\[Page \d+\](?:\s|$)", part):
        return part
    markers = list(PAGE_MARKER_RE.finditer(full_text, 0, start))
    if not markers:
        return part
    return f"{markers[-1].group(0)}\n{part}"

def prepare_paper_text(paper_text: str) -> str:
    """Drop the reference list, then keep the start and end of long papers."""
    text = paper_text
    headings = list(REFERENCES_HEADING.finditer(text))
    # Only cut at a heading in the back half, so a "References" line in a
    # table of contents does not wipe out the paper.
    if headings and headings[-1].start() > len(text) * 0.5:
        text = text[: headings[-1].start()]
    if len(text) <= HEAD_CHARS + TAIL_CHARS:
        return text
    head, tail = text[:HEAD_CHARS], text[-TAIL_CHARS:]
    middle = text[HEAD_CHARS:-TAIL_CHARS]
    parts = [head]
    # Discussion sections often hold the limitations, so keep middle
    # passages that mention them, up to MIDDLE_CHARS in total.
    budget, last_end = MIDDLE_CHARS, 0
    for match in LIMITATION_WORDS.finditer(middle):
        start = max(match.start() - MIDDLE_WINDOW, last_end)
        end = min(match.end() + MIDDLE_WINDOW, len(middle))
        if end <= start:
            continue
        if end - start > budget:
            break
        parts.append(_carry_page_marker(middle[start:end], HEAD_CHARS + start, text))
        budget -= end - start
        last_end = end
    parts.append(_carry_page_marker(tail, len(text) - TAIL_CHARS, text))
    return OMITTED_MARKER.join(parts)

def looks_empty(fields: dict) -> bool:
    """True when no paper content was found (not a paper, or unreadable)."""
    content = ("Title", "Methodology", "Results", "Limitations", "Research Gap")
    return all(
        str(fields.get(f, "unknown")).strip().lower().startswith("unknown")
        or str(fields.get(f, "")).strip() == NOT_STATED
        for f in content
    )

def normalise_title(title: str) -> str:
    """Lowercase letters and digits only, for spotting the same paper twice."""
    return re.sub(r"[^a-z0-9]", "", str(title).lower())

def normalise_doi(value) -> str:
    """'https://doi.org/10.1/x' or 'doi:10.1/x' -> '10.1/x'."""
    text = str(value or "").strip()
    text = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", text, flags=re.I)
    text = re.sub(r"^doi:\s*", "", text, flags=re.I)
    return text.strip().rstrip(".,;]")

def _parse_json_object(content: str) -> dict:
    """Parse the first JSON object in an LLM reply (handles fences and chatter)."""
    content = content.strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start, end = content.find("{"), content.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(content[start : end + 1])

def strip_bad_pages(text: str, page_count: int) -> str:
    """Remove page citations outside the PDF (LLM guesses) and tidy spacing."""

    def keep_valid_citation(match):
        pages = [int(number) for number in re.findall(r"\d+", match.group(0))]
        if any(page < 1 or page > page_count for page in pages):
            return ""
        return match.group(0)

    text = PAGE_CITATION_RE.sub(keep_valid_citation, text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return re.sub(r"[ \t]+([.,;:!?])", r"\1", text)

def extract_fields_llm(
    llm,
    paper_text: str,
    page_count: int | None = None,
    page_texts: list[tuple[int, str]] | None = None,
    trusted: dict | None = None,
) -> dict:
    """Ask the LLM for the fields with a verbatim quote behind every
    statement, then keep only what grounding.verify_extraction proves.

    page_texts are the real PDF pages [(1-based page, text)]; quotes are
    searched there. trusted holds the user's own library metadata (used
    as-is). Adds "_evidence" and "_removed" keys for the app. Retries once
    if the reply is not valid JSON; then falls back to heuristics.
    """
    del page_count  # pages now come from where the quote is really found
    if page_texts is None:
        page_texts = [(1, paper_text)]
    prompt = EXTRACTION_PROMPT.format(paper_text=prepare_paper_text(paper_text))
    last_error = None
    for _attempt in range(2):
        try:
            response = llm.invoke(prompt)
            raw = _parse_json_object(str(response.content))
            if not isinstance(raw, dict):
                raise ValueError("LLM reply is not a JSON object")
            fields, evidence, removed = verify_extraction(raw, page_texts, trusted)
            fields["DOI"] = normalise_doi(fields.get("DOI", ""))
            fields["_evidence"] = evidence
            fields["_removed"] = removed
            return fields
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    print(f"WARNING: LLM extraction failed ({last_error}); using heuristics.")
    return extract_fields_heuristic(paper_text, reason="LLM extraction failed")

def extract_fields_heuristic(
    paper_text: str, reason: str = "no LLM key set - heuristic mode"
) -> dict:
    """Rule-based fallback: regex the obvious fields from the first page."""
    head = paper_text[:3000]

    year = re.search(r"\b(19|20)\d{2}\b", head)
    title = "unknown"
    for line in head.splitlines():
        line = line.strip()
        if len(line) > 20 and not line.isupper() and not line.isdigit():
            title = line[:120]
            break

    authors = "unknown"
    for line in head.splitlines():
        if re.search(r"[A-Z][a-z]+ [A-Z]\.?,? [A-Z][a-z]+", line):
            authors = line.strip()[:150]
            break

    doi_match = re.search(r"\b10\.\d{4,9}/[^\s\"<>]+", head)
    doi = normalise_doi(re.sub(r"[)\]}>.,;]+$", "", doi_match.group(0))) if doi_match else ""

    return {
        "Title": title,
        "Authors": authors,
        "Year": year.group(0) if year else "unknown",
        "Journal": "unknown",
        "Methodology": f"unknown ({reason})",
        "Results": f"unknown ({reason})",
        "Limitations": f"unknown ({reason})",
        "Research Gap": f"unknown ({reason})",
        "Volume": "",
        "Issue": "",
        "Pages": "",
        "DOI": doi,
        "_evidence": {},
        "_removed": {},
    }
