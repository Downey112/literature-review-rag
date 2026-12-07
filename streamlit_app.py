"""
streamlit_app.py
----------------
The website: a Streamlit app for a literature review matrix + RAG chatbot.

- Shows the literature matrix (output/literature_matrix.csv) with a CSV
  download button.
- Chatbot answers questions about the papers with retrieval-augmented
  generation (FAISS retrieval + an OpenAI-compatible LLM, e.g. ILMU
  ilmu-glm-5.3). If no API key is set, falls back to retrieval-only mode
  (shows the most relevant passages from the papers).

Configuration (any of these, checked in order):
  1. Streamlit secrets (Settings > Secrets on Streamlit Community Cloud):
       LLM_API_KEY = "..."
       LLM_BASE_URL = "https://api.ilmu.ai/v1"
       LLM_MODEL = "ilmu-glm-5.3"
  2. A .env file in the project root with the same variable names.
  3. Environment variables.
"""

import os
from pathlib import Path, PureWindowsPath

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"
CSV_PATH = PROJECT_ROOT / "output" / "literature_matrix.csv"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_BASE_URL = "https://api.ilmu.ai/v1"
DEFAULT_MODEL = "ilmu-glm-5.3"


def get_llm_config() -> dict:
    """Collect LLM settings from Streamlit secrets, .env, or the environment."""
    load_dotenv()  # optional .env support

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


@st.cache_resource
def load_retriever():
    """Load the FAISS vector store as a retriever (cached across reruns)."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = FAISS.load_local(
        str(VECTORSTORE_DIR), embeddings, allow_dangerous_deserialization=True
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
        f"[{PureWindowsPath(d.metadata.get('source', 'unknown')).name}]\n{d.page_content}"
        for d in docs
    )
    llm = ChatOpenAI(
        model=cfg["model"],
        temperature=0.0,
        api_key=cfg["api_key"],
        base_url=cfg["base_url"],
    )
    chain = RAG_PROMPT | llm
    response = chain.invoke({"context": context, "question": question})
    return response.content, docs


def answer_retrieval_only(retriever, question: str):
    """No-LLM fallback: return the most relevant passages verbatim."""
    docs = retriever.invoke(question)[:4]
    passages = []
    for i, doc in enumerate(docs, 1):
        snippet = doc.page_content[:600].strip()
        src = PureWindowsPath(doc.metadata.get("source", "unknown")).name
        passages.append(f"**{i}. {src}**\n\n> {snippet}")
    header = (
        "No LLM API key is set, so here are the most relevant passages "
        "retrieved from the papers (retrieval-only mode):\n\n---\n\n"
    )
    return header + "\n\n---\n\n".join(passages), docs


def main():
    st.set_page_config(page_title="Literature Review RAG", page_icon="📚")
    st.title("📚 Literature Review Matrix + RAG Chatbot")
    st.caption(
        "Structured extraction of academic papers into a review matrix, plus "
        "retrieval-augmented Q&A over the same corpus."
    )

    cfg = get_llm_config()
    if cfg["api_key"]:
        st.sidebar.success(f"LLM connected: `{cfg['model']}`")
    else:
        st.sidebar.warning("No LLM_API_KEY - running in retrieval-only mode.")

    # ------------------------- Literature matrix --------------------------
    st.header("Literature Review Matrix")
    if CSV_PATH.exists():
        df = pd.read_csv(CSV_PATH)
        st.dataframe(df, width="stretch")
        st.download_button(
            "Download matrix (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="literature_matrix.csv",
            mime="text/csv",
        )
    else:
        st.info(
            "No matrix yet - run `python build_matrix.py` (with papers in "
            "`data/`) to generate `output/literature_matrix.csv`."
        )

    # ------------------------------ Chatbot -------------------------------
    st.header("Ask the Literature")
    if not VECTORSTORE_DIR.exists():
        st.error(
            "Vector store not found - run `python build_matrix.py` first to "
            "index the papers in `data/`."
        )
        st.stop()

    retriever = load_retriever()

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hi! Ask me anything about the papers in this literature "
                    "review, e.g. *What methods are used across the papers?* "
                    "or *What limitations do the authors report?*"
                ),
            }
        ]

    for msg in st.session_state.messages:
        st.chat_message(msg["role"]).write(msg["content"])

    if question := st.chat_input("Your question about the literature..."):
        st.session_state.messages.append({"role": "user", "content": question})
        st.chat_message("user").write(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching the literature..."):
                try:
                    if cfg["api_key"]:
                        answer, docs = answer_with_llm(cfg, retriever, question)
                    else:
                        answer, docs = answer_retrieval_only(retriever, question)
                    sources = sorted(
                        {
                            PureWindowsPath(d.metadata.get("source", "unknown")).name
                            for d in docs
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    answer = f"Sorry, an error occurred: {exc}"
                    sources = []

            st.markdown(answer)
            if sources:
                st.caption("Sources: " + ", ".join(sources))
        st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()