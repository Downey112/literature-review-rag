"""
streamlit_app.py
----------------
The website: a Streamlit app for a literature review matrix + RAG chatbot.

- Shows the literature matrix with a CSV download button and per-paper detail.
- Answers questions from retrieved passages, with sources shown per answer.
- Accepts session-only PDF uploads for matrix extraction and retrieval.

Configuration (any of these, checked in order):
  1. Streamlit secrets (Settings > Secrets on Streamlit Community Cloud):
       LLM_API_KEY = "..."
       LLM_BASE_URL = "https://api.ilmu.ai/v1"
       LLM_MODEL = "ilmu-glm-5.3"
  2. A .env file in the project root with the same variable names.
  3. Environment variables.
"""

import io
import os
from pathlib import Path, PureWindowsPath

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader

from build_matrix import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    FIELDS,
    extract_fields_heuristic,
    extract_fields_llm,
)
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"
CSV_PATH = PROJECT_ROOT / "output" / "literature_matrix.csv"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_BASE_URL = "https://api.ilmu.ai/v1"
DEFAULT_MODEL = "ilmu-glm-5.3"
MAX_SESSION_PDFS = 5

SUGGESTED_QUESTIONS = [
    "What does the Adam paper propose?",
    "Which limitations do the authors report?",
    "How do the three papers evaluate their methods?",
]
USER_AVATAR = ":material/person:"
ASSISTANT_AVATAR = ":material/menu_book:"


def get_llm_config() -> dict:
    """Collect LLM settings from Streamlit secrets, .env, or the environment."""
    load_dotenv()

    def pick(name: str, default=None):
        try:
            if name in st.secrets and st.secrets[name]:
                return st.secrets[name]
        except Exception:  # st.secrets raises if no secrets file
            pass
        return os.environ.get(name) or default

    return {
        "api_key": pick("LLM_API_KEY"),
        "base_url": pick("LLM_BASE_URL", DEFAULT_BASE_URL),
        "model": pick("LLM_MODEL", DEFAULT_MODEL),
    }


def make_llm(cfg):
    return ChatOpenAI(
        model=cfg["model"],
        temperature=0.0,
        api_key=cfg["api_key"],
        base_url=cfg["base_url"],
    )


@st.cache_resource
def get_embeddings():
    """Load and cache the embedding model."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


@st.cache_resource
def load_retriever():
    """Load the shared FAISS index as a cached base retriever."""
    vectorstore = FAISS.load_local(
        str(VECTORSTORE_DIR),
        get_embeddings(),
        allow_dangerous_deserialization=True,
    )
    return vectorstore.as_retriever(search_kwargs={"k": 4})


RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions about a collection of academic papers. "
            "Use ONLY the context below, which contains excerpts retrieved "
            "from the papers. Cite the source file names when possible. "
            "If the context does not contain the answer, say so plainly.\n\n"
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


def answer_with_llm(cfg, retriever, question: str):
    """RAG answer: retrieve top passages, then let the LLM answer with them."""
    docs = retriever.invoke(question)[:4]
    context = "\n\n---\n\n".join(
        f"[{PureWindowsPath(d.metadata.get('source', 'unknown')).name}]\n"
        f"{d.page_content}"
        for d in docs
    )
    response = (RAG_PROMPT | make_llm(cfg)).invoke(
        {"context": context, "question": question}
    )
    return response.content, docs


def answer_retrieval_only(retriever, question: str):
    """No-LLM fallback: return the most relevant passages verbatim."""
    docs = retriever.invoke(question)[:4]
    passages = []
    for i, doc in enumerate(docs, 1):
        snippet = doc.page_content[:600].strip()
        source = PureWindowsPath(doc.metadata.get("source", "unknown")).name
        passages.append(f"**{i}. {source}**\n\n> {snippet}")
    header = (
        "No LLM API key is set, so here are the most relevant passages "
        "retrieved from the papers (retrieval-only mode):\n\n---\n\n"
    )
    return header + "\n\n---\n\n".join(passages), docs


def _source_names(docs):
    return sorted(
        {PureWindowsPath(d.metadata.get("source", "unknown")).name for d in docs}
    )


def _render_sources(sources):
    if sources:
        st.markdown(
            "Sources: " + " ".join(f":gray-badge[{source}]" for source in sources)
        )


def _render_message(message):
    avatar = USER_AVATAR if message["role"] == "user" else ASSISTANT_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        if message.get("error"):
            st.error(message["content"])
        else:
            st.markdown(message["content"])
        _render_sources(message.get("sources", []))


def _format_year(value):
    """Show years without separators; keep non-numeric values like 'unknown'."""
    if pd.isna(value):
        return ""
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return str(value)


def _combined_matrix(base_df):
    extra_rows = st.session_state.extra_rows
    if base_df is None:
        base_df = pd.DataFrame(columns=list(FIELDS) + ["Source_file"])
    if extra_rows:
        combined = pd.concat(
            [base_df, pd.DataFrame(extra_rows)], ignore_index=True, sort=False
        )
    else:
        combined = base_df.copy()
    if "Year" in combined.columns:
        combined["Year"] = combined["Year"].map(_format_year)
    return combined


def _process_uploads(files, cfg):
    """Extract matrix rows and chunks for PDFs not processed yet this session."""
    processed_ids = st.session_state.processed_ids
    uploaded_ids = st.session_state.uploaded_ids

    accepted, overflow = [], False
    for uploaded_file in files:
        file_id = f"{uploaded_file.name}:{uploaded_file.size}"
        if file_id not in uploaded_ids:
            if len(uploaded_ids) >= MAX_SESSION_PDFS:
                overflow = True
                continue
            uploaded_ids.add(file_id)
        accepted.append((uploaded_file, file_id))

    if overflow:
        st.warning(f"Only the first {MAX_SESSION_PDFS} PDFs are used in this session.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )

    for uploaded_file, file_id in accepted:
        if file_id in processed_ids:
            continue
        # Record the attempt so reruns don't reprocess a bad file.
        processed_ids.add(file_id)
        try:
            with st.status(f"Reading {uploaded_file.name}...") as status:
                reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
                page_docs = []
                for i, page in enumerate(reader.pages):
                    text = page.extract_text() or ""
                    if text.strip():
                        page_docs.append(
                            Document(
                                page_content=text,
                                metadata={"source": uploaded_file.name, "page": i},
                            )
                        )
                full_text = "\n\n".join(d.page_content for d in page_docs).strip()

                if not full_text:
                    status.update(
                        label=f"Skipped {uploaded_file.name}: no text found",
                        state="error",
                    )
                    st.warning(
                        f"{uploaded_file.name}: no text found. It may be a "
                        "scanned PDF; try one with selectable text."
                    )
                    continue

                status.update(label=f"Extracting fields from {uploaded_file.name}...")
                if cfg["api_key"]:
                    fields = extract_fields_llm(make_llm(cfg), full_text)
                else:
                    fields = extract_fields_heuristic(full_text)
                row = {field: fields.get(field, "") for field in FIELDS}
                row["Source_file"] = uploaded_file.name

                st.session_state.extra_rows.append(row)
                st.session_state.uploaded_chunks.extend(
                    splitter.split_documents(page_docs)
                )
                st.session_state.session_store_dirty = True
                status.update(
                    label=f"Added {uploaded_file.name}", state="complete"
                )
            st.toast(f"Added {uploaded_file.name}", icon=":material/check_circle:")
        except Exception as exc:  # noqa: BLE001
            st.error(
                f"Could not read {uploaded_file.name}. Check that it is a "
                "readable PDF with selectable text, then upload it again. "
                f"Details: {exc}"
            )


def _get_active_retriever():
    """Session retriever (base + uploads) when uploads exist, else the base."""
    if not VECTORSTORE_DIR.exists():
        st.error(
            "The paper index is not available. Add papers to `data/` and run "
            "`python build_matrix.py` to create the matrix and index."
        )
        return None

    if st.session_state.uploaded_chunks:
        if (
            st.session_state.session_store is None
            or st.session_state.session_store_dirty
        ):
            try:
                with st.spinner("Adding your PDFs to the search index..."):
                    # A fresh copy, so uploads never change the shared index.
                    store = FAISS.load_local(
                        str(VECTORSTORE_DIR),
                        get_embeddings(),
                        allow_dangerous_deserialization=True,
                    )
                    store.add_documents(st.session_state.uploaded_chunks)
                    st.session_state.session_store = store
                    st.session_state.session_store_dirty = False
            except Exception as exc:  # noqa: BLE001
                st.error(
                    "Could not add your PDFs to the search index. Try uploading "
                    f"them again. Details: {exc}"
                )
                return None
        return st.session_state.session_store.as_retriever(search_kwargs={"k": 4})

    try:
        with st.spinner("Loading the paper index..."):
            return load_retriever()
    except Exception as exc:  # noqa: BLE001
        st.error(
            "Could not load the paper index. Check that `vectorstore/` contains "
            "a valid index; run `python build_matrix.py` to rebuild it. "
            f"Details: {exc}"
        )
        return None


def _init_state():
    defaults = {
        "messages": [],
        "suggestion_epoch": 0,
        "processed_ids": set(),
        "uploaded_ids": set(),
        "extra_rows": [],
        "uploaded_chunks": [],
        "session_store": None,
        "session_store_dirty": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def main():
    st.set_page_config(
        page_title="Literature Review Matrix and Paper Q&A", layout="centered"
    )
    # Streamlit fades captions to 0.6 opacity (3.95:1 on the light ground);
    # 0.72 keeps them secondary but above 4.5:1 contrast.
    st.html("<style>[data-testid='stCaptionContainer']{opacity:.72 !important}</style>")
    _init_state()
    cfg = get_llm_config()

    base_df = None
    if CSV_PATH.exists():
        try:
            base_df = pd.read_csv(CSV_PATH)
        except Exception as exc:  # noqa: BLE001
            st.error(
                "Could not read the literature matrix. Check that "
                "`output/literature_matrix.csv` is a valid CSV. "
                f"Details: {exc}"
            )
    else:
        st.info(
            "The literature matrix is not available yet. Add papers to `data/` "
            "and run `python build_matrix.py` to generate it."
        )

    # ------------------------------ Header --------------------------------
    st.title("Literature review matrix and paper Q&A")
    fact_line = st.empty()

    uploaded_files = st.file_uploader(
        "Add your own PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        help=f"Up to {MAX_SESSION_PDFS} PDFs per session, 20 MB each.",
    )
    privacy = "Files stay in this browser session and are not saved."
    if cfg["api_key"]:
        privacy += (
            f" Their text is sent to the LLM ({cfg['model']}) to fill the "
            "matrix and answer questions."
        )
    st.caption(privacy)
    if uploaded_files:
        _process_uploads(uploaded_files, cfg)

    df = _combined_matrix(base_df)
    fact_line.caption(f"{len(df)} papers · {len(FIELDS)} fields extracted per paper")

    # ------------------------------ Sidebar -------------------------------
    uploaded_sources = {row.get("Source_file") for row in st.session_state.extra_rows}
    with st.sidebar:
        st.title("About this app")
        if cfg["api_key"]:
            st.badge(
                f"LLM: {cfg['model']}", icon=":material/check_circle:", color="green"
            )
        else:
            st.badge("Retrieval-only", icon=":material/info:", color="orange")

        st.subheader("Papers in the corpus")
        if not df.empty and "Title" in df.columns:
            for _, paper in df.iterrows():
                parts = [
                    str(paper.get(col, "")) for col in ("Title", "Year", "Journal")
                ]
                line = " · ".join(p for p in parts if p and p != "nan")
                if paper.get("Source_file") in uploaded_sources:
                    line += " (uploaded)"
                st.write(line)
        else:
            st.write("No papers yet.")

        st.subheader("How it works")
        st.markdown(
            "1. Upload PDFs here, or add them to `data/` and run "
            "`python build_matrix.py`.\n"
            "2. The app extracts the matrix fields and indexes each paper's text.\n"
            "3. Ask a question; answers use retrieved passages and show their "
            "sources."
        )
        st.markdown(
            "Use your own papers: [follow the README setup]"
            "(https://github.com/Downey112/literature-review-rag)"
        )

    ask_tab, read_tab = st.tabs(
        [":material/forum: Ask the papers", ":material/table_view: Read the papers"]
    )
    with ask_tab:
        _render_chat(cfg)
    with read_tab:
        _render_matrix(df)


def _render_chat(cfg):
    heading_col, action_col = st.columns([4, 1], vertical_alignment="bottom")
    with heading_col:
        st.subheader("Ask the papers a question")
    with action_col:
        if st.button(
            "New chat",
            icon=":material/add_comment:",
            disabled=not st.session_state.messages,
            width="stretch",
        ):
            st.session_state.messages = []
            st.session_state.suggestion_epoch += 1
            st.rerun()

    st.caption(
        "Answers use retrieved passages only. Source files are shown with each answer."
    )
    if not cfg["api_key"]:
        st.info(
            "Retrieval-only mode: without an LLM API key, responses show relevant "
            "passages from the papers verbatim."
        )

    retriever = _get_active_retriever()

    if not st.session_state.messages:
        st.write("Pick a suggested question or type your own below.")
    for message in st.session_state.messages:
        _render_message(message)

    if retriever is not None:
        selected_question = st.pills(
            "Suggested questions",
            SUGGESTED_QUESTIONS,
            selection_mode="single",
            key=f"suggested_question_{st.session_state.suggestion_epoch}",
        )
        chat_question = st.chat_input("Ask the papers a question")
        question = chat_question or selected_question

        if question:
            st.session_state.messages.append(
                {"role": "user", "content": question, "sources": []}
            )
            with st.chat_message("user", avatar=USER_AVATAR):
                st.markdown(question)
            with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
                try:
                    with st.spinner("Searching the papers..."):
                        if cfg["api_key"]:
                            answer, docs = answer_with_llm(cfg, retriever, question)
                        else:
                            answer, docs = answer_retrieval_only(retriever, question)
                    reply = {
                        "role": "assistant",
                        "content": answer,
                        "sources": _source_names(docs),
                    }
                except Exception as exc:  # noqa: BLE001
                    reply = {
                        "role": "assistant",
                        "content": (
                            "Could not search the papers. Check that the paper "
                            "index is valid and, if using an LLM, confirm "
                            "`LLM_API_KEY`, `LLM_BASE_URL` and `LLM_MODEL` in "
                            f"Streamlit secrets. Details: {exc}"
                        ),
                        "sources": [],
                        "error": True,
                    }
            st.session_state.messages.append(reply)
            st.session_state.suggestion_epoch += 1
            st.rerun()

def _render_matrix(df):
    if df.empty:
        st.info(
            "No papers yet. Upload a PDF above, or add papers to `data/` and run "
            "`python build_matrix.py`."
        )
    else:
        st.subheader("Read a paper's details")
        if "Title" in df.columns:
            selected_title = st.selectbox(
                "Select a paper", df["Title"].astype(str).tolist()
            )
            paper = df.loc[df["Title"].astype(str) == selected_title].iloc[0]
            tabs = st.tabs(["Methodology", "Results", "Limitations"])
            for tab, field in zip(tabs, ("Methodology", "Results", "Limitations")):
                with tab:
                    value = paper.get(field)
                    if value is None or pd.isna(value):
                        st.write(f"No {field.lower()} recorded for this paper.")
                    else:
                        st.write(str(value))

        st.subheader("Literature review matrix")
        widths = {
            "Title": "large",
            "Methodology": "large",
            "Results": "large",
            "Limitations": "large",
            "Authors": "medium",
            "Journal": "medium",
            "Year": "small",
            "Source_file": "small",
        }
        st.dataframe(
            df,
            column_config={
                col: st.column_config.TextColumn(width=w)
                for col, w in widths.items()
                if col in df.columns
            },
            hide_index=True,
            width="stretch",
        )
        st.download_button(
            "Download matrix as CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="literature_matrix.csv",
            mime="text/csv",
            icon=":material/download:",
        )


if __name__ == "__main__":
    main()
