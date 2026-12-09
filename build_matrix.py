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

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

EXTRACTION_PROMPT = """You are a research assistant. From the following scientific paper text, extract
exactly these eight fields:
Title, Authors, Year, Journal, Methodology, Results, Limitations, Research Gap.

Research Gap is what this paper leaves open: the unanswered question, missing
data, untested setting or future work the authors point to, or that follows
directly from its limitations. Base it on the paper itself, not general
knowledge.

Return ONLY a valid JSON object with those eight keys. Use "unknown" for any
field you cannot determine. Keep Methodology, Results, Limitations and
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


def extract_fields_llm(llm, paper_text: str) -> dict:
    """Ask the LLM to extract the eight fields; return a dict."""
    max_chars = 12000  # truncate very long papers to stay in context
    prompt = EXTRACTION_PROMPT.format(paper_text=paper_text[:max_chars])
    try:
        response = llm.invoke(prompt)
        content = response.content.strip()
        if content.startswith("```"):  # strip markdown code fences
            content = content.strip("`").lstrip("json").strip()
        fields = json.loads(content)
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: LLM extraction failed ({exc}); using heuristics.")
        return extract_fields_heuristic(paper_text)
    return {f: str(fields.get(f, "unknown")) for f in FIELDS}


def extract_fields_heuristic(paper_text: str) -> dict:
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

    return {
        "Title": title,
        "Authors": authors,
        "Year": year.group(0) if year else "unknown",
        "Journal": "unknown",
        "Methodology": "unknown (no LLM key set - heuristic mode)",
        "Results": "unknown (no LLM key set - heuristic mode)",
        "Limitations": "unknown (no LLM key set - heuristic mode)",
        "Research Gap": "unknown (no LLM key set - heuristic mode)",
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
            row = extract_fields_llm(llm, full_text)
        else:
            print(f"Extracting fields from {path.name} (heuristics) ...")
            row = extract_fields_heuristic(full_text)
        row["Source_file"] = path.name
        rows.append(row)
        print(f"  -> {row['Title']} ({row['Year']})")

    df = pd.DataFrame(rows, columns=FIELDS + ["Source_file"])
    df.to_csv(CSV_PATH, index=False)
    print(f"Literature matrix written to {CSV_PATH} ({len(df)} rows).")

    build_vectorstore(all_docs)
    print("Done. Run `streamlit run streamlit_app.py` to start the website.")


if __name__ == "__main__":
    main()