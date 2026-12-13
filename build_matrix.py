"""
build_matrix.py
---------------
Step 1 of the literature review RAG pipeline.

1. Loads every PDF/TXT file in ./data.
2. Extracts eight fields from each paper with an OpenAI-compatible LLM
   (default: ILMU ilmu-glm-5.3):
   Title, Authors, Year, Journal, Methodology, Results, Limitations,
   Research Gap.
   If no LLM_API_KEY is set, falls back to simple heuristics.
3. Writes the literature matrix to output/literature_matrix.csv.
4. Splits the full texts and builds a FAISS vector store in ./vectorstore
   using HuggingFaceEmbeddings, for retrieval-augmented chat.

Configuration: LLM_API_KEY, LLM_BASE_URL (default https://api.ilmu.ai/v1),
LLM_MODEL (default ilmu-glm-5.3) from a .env file or the environment.
"""

import json
import os
import re
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"
CSV_PATH = OUTPUT_DIR / "literature_matrix.csv"

DEFAULT_BASE_URL = "https://api.ilmu.ai/v1"
DEFAULT_MODEL = "ilmu-glm-5.3"

FIELDS = [
    "Title",
    "Authors",
    "Year",
    "Journal",
    "Methodology",
    "Results",
    "Limitations",
    "Research Gap",
]

# Publication details for references (APA, BibTeX). Kept apart from FIELDS so
# summaries, checks and comparisons stay about the paper's content.
CITATION_FIELDS = ["Volume", "Issue", "Pages", "DOI"]

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

EXTRACTION_PROMPT = """You are a research assistant. From the following scientific paper text, extract
exactly these 12 fields:
Title, Authors, Year, Journal, Methodology, Results, Limitations, Research Gap,
Volume, Issue, Pages, DOI.

Research Gap is what this paper leaves open: the unanswered question, missing
data, untested setting or future work the authors point to. If the authors do
not state future work, derive the gap from the limitations, scope or
assumptions the paper itself describes (for example a single dataset, one
country, a small sample or an untested condition). Base it on the paper
itself, not general knowledge. Use "unknown" only when the text gives no
basis at all.

For Limitations, report the limitations the authors state. If they state
none, write "Not stated by the authors." and then name any clear scope
limits of the study (for example one dataset or one industry).

In Limitations and Research Gap, start every sentence that is your own
reading of the paper, rather than something the authors state, with the
exact marker "[Inferred] ". Do not mark the authors' own statements. For
example: "Not stated by the authors. [Inferred] Only one telecom dataset was
used (p. 3)." or "The authors call for testing deep learning models (p. 12).
[Inferred] Other industries remain untested (p. 3)."

The text may be the start and the end of a long paper, with passages from
the middle that mention limitations or future work, joined by
"[... part of the paper omitted ...]" markers. Limitations and future work
are usually near the end. Write every field about the paper itself: never
mention the provided text, truncation or omitted parts.

The text may also contain standalone page markers in the form "[Page N]".
These identify 1-based PDF page positions. In every sentence or claim in
Methodology, Results, Limitations and Research Gap, put its supporting page
citation at the end, using "(p. 5)" for one page or "(pp. 5-6)" for a
continuous range. Use a plain hyphen (-) for page ranges and use only page
numbers shown in the markers. Do not add page numbers to Title, Authors,
Year, Journal, Volume, Issue, Pages or DOI. If there are no page markers,
for example in a .txt file, do not add page numbers.

Journal is the journal or conference name only, without volume, issue or
pages. Volume, Issue and Pages are the printed publication details from the
paper's header, footer or first page; Pages is the article's printed page
range, for example "1-22", not the PDF page markers or a page count. Some
journals print an article number instead of a page range (for example
"Algorithms 2024, 17, 231" or "Article 104512"); then Pages is that article
number, for example "231". Never invent a range. DOI is the bare DOI,
for example "10.3390/a17060231", without https://doi.org/ or "doi:". Use ""
(an empty string), not "unknown", for Volume, Issue, Pages or DOI when the
paper does not show them.

If the document is not a research paper at all (for example an invoice,
policy, letter or form), return "unknown" for every field.

If the paper is a review or survey, Methodology is how the literature was
searched and selected, Results are the review's main findings or themes, and
Limitations and Research Gap are the gaps the review identifies in the field.

Return ONLY a valid JSON object with those 12 keys. Use "unknown" for any
other field you cannot determine. Keep Methodology, Results, Limitations and
Research Gap concise (2-4 sentences each).
Write maths with plain Unicode symbols, not LaTeX, so it reads in a table
and a CSV file: β₁ = 0.9, O(1/√T), x², ≤, ≥, ≈, ∑, ∞, θ, ∇f(x).

--- PAPER TEXT START ---
{paper_text}
--- PAPER TEXT END ---

JSON:
"""


# ---------------------------------------------------------------------------
# LLM setup (OpenAI-compatible, e.g. ILMU ilmu-glm-5.3)
# ---------------------------------------------------------------------------
def get_llm():
    """Return a ChatOpenAI wired to the configured endpoint, or None."""
    load_dotenv()
    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        return None
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.environ.get("LLM_MODEL", DEFAULT_MODEL),
        temperature=0.0,
        api_key=api_key,
        base_url=os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL),
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_documents(data_dir: Path):
    """Load all PDF and TXT files from data_dir. Returns list of (path, docs)."""
    if not data_dir.exists():
        print(f"ERROR: data directory not found: {data_dir}")
        sys.exit(1)

    loaded = []
    for path in sorted(data_dir.iterdir()):
        if path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(path))
        elif path.suffix.lower() == ".txt":
            loader = TextLoader(str(path), encoding="utf-8", autodetect_encoding=True)
        else:
            continue
        try:
            docs = loader.load()
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING: could not load {path.name}: {exc}")
            continue
        loaded.append((path, docs))
        print(f"Loaded {path.name} ({len(docs)} page/section documents)")

    if not loaded:
        print(f"ERROR: no PDF/TXT files found in {data_dir}")
        sys.exit(1)
    return loaded


# How much paper text the LLM sees. Limitations and future work sit near the
# end, so a long paper is sent as its start plus its end, not just its start.
HEAD_CHARS = 16000
TAIL_CHARS = 16000
OMITTED_MARKER = "\n\n[... part of the paper omitted ...]\n\n"
MIDDLE_CHARS = 8000
MIDDLE_WINDOW = 1200
# Page markers let the LLM cite the PDF page each claim comes from.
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


def extract_fields_llm(llm, paper_text: str, page_count: int | None = None) -> dict:
    """Ask the LLM to extract the eight fields; return a dict.

    Retries once if the reply is not valid JSON. If both tries fail, falls
    back to heuristics and says the LLM extraction failed.
    """
    prompt = EXTRACTION_PROMPT.format(paper_text=prepare_paper_text(paper_text))
    last_error = None
    for _attempt in range(2):
        try:
            response = llm.invoke(prompt)
            fields = _parse_json_object(str(response.content))
            if not isinstance(fields, dict):
                raise ValueError("LLM reply is not a JSON object")
            extracted = {f: str(fields.get(f, "unknown")) for f in FIELDS}
            if page_count is not None:
                extracted = {
                    field: strip_bad_pages(value, page_count)
                    for field, value in extracted.items()
                }
            for field in CITATION_FIELDS:
                value = str(fields.get(field) or "").strip()
                extracted[field] = "" if value.lower() == "unknown" else value
            extracted["DOI"] = normalise_doi(extracted["DOI"])
            return extracted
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
    }


def build_vectorstore(all_docs):
    """Split documents and build a FAISS vector store."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(all_docs)
    print(f"Split documents into {len(chunks)} chunks for retrieval.")

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(str(VECTORSTORE_DIR))
    print(f"FAISS vector store saved to {VECTORSTORE_DIR}")
    return vectorstore


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    llm = get_llm()
    if llm:
        print(f"LLM extraction enabled: {llm.model_name}")
    else:
        print("No LLM_API_KEY set - using heuristic extraction.")

    OUTPUT_DIR.mkdir(exist_ok=True)
    loaded = load_documents(DATA_DIR)

    rows = []
    all_docs = []
    for path, docs in loaded:
        all_docs.extend(docs)
        full_text = "\n".join(doc.page_content for doc in docs)
        if llm:
            print(f"Extracting fields from {path.name} ...")
            if path.suffix.lower() == ".pdf":
                paper_text = paper_text_with_pages(
                    [(int(doc.metadata["page"]) + 1, doc.page_content) for doc in docs]
                )
                row = extract_fields_llm(llm, paper_text, page_count=len(docs))
            else:
                row = extract_fields_llm(llm, full_text)
        else:
            print(f"Extracting fields from {path.name} (heuristics) ...")
            row = extract_fields_heuristic(full_text)
        row["Source_file"] = path.name
        rows.append(row)
        print(f"  -> {row['Title']} ({row['Year']})")

    df = pd.DataFrame(rows, columns=FIELDS + CITATION_FIELDS + ["Source_file"])
    df.to_csv(CSV_PATH, index=False)
    print(f"Literature matrix written to {CSV_PATH} ({len(df)} rows).")

    build_vectorstore(all_docs)
    print("Done. Run `streamlit run streamlit_app.py` to start the website.")


if __name__ == "__main__":
    main()