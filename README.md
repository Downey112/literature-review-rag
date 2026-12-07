# Literature Review Matrix + RAG Chatbot

A portfolio project: turn a folder of academic papers (PDF/TXT) into a
structured **literature review matrix** and a **retrieval-augmented chatbot**
that answers questions about those papers with source citations.

Built with Streamlit, LangChain, FAISS, sentence-transformers
(all-MiniLM-L6-v2 embeddings), and any OpenAI-compatible LLM
(default: ILMU `ilmu-glm-5.3`).

## Features

- **LLM-assisted extraction** — seven fields per paper:
  Title, Authors, Year, Journal, Methodology, Results, Limitations
  (with a rule-based heuristic fallback if no API key is set).
- **Literature matrix** — displayed as a table in the app + downloadable CSV.
- **RAG chatbot** — questions answered from retrieved passages only,
  with the source files cited. Falls back to retrieval-only mode
  (relevant passages, verbatim) if no API key is set.
- **Upload your own PDFs** — up to 5 per browser session; each is added to
  the matrix and the search index for that session only (nothing is saved).
- **New chat** — start a fresh conversation without losing uploaded papers.
- **Light and dark themes** — follows the system setting.
- **Sample corpus included** — three classic ML papers from arXiv
  (Attention Is All You Need, Word2Vec, Adam).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Set your LLM credentials in a `.env` file in the project root (git-ignored):

```
LLM_API_KEY=your_key_here
LLM_BASE_URL=https://api.ilmu.ai/v1
LLM_MODEL=ilmu-glm-5.3
```

Any OpenAI-compatible endpoint works; the defaults target the ILMU API.

## Usage

```bash
# 1. Build the matrix + vector store from data/*.pdf|*.txt
python build_matrix.py

# 2. Launch the website
streamlit run streamlit_app.py
```

On Streamlit Community Cloud, put the same three variables in the app's
**Settings → Secrets** instead of `.env`.

## Project layout

```
├── data/                     # input papers (3 sample arXiv PDFs included)
├── output/literature_matrix.csv   # generated extraction matrix
├── vectorstore/              # FAISS index (generated)
├── build_matrix.py           # extraction + CSV + vector store pipeline
├── streamlit_app.py          # the website (matrix + chatbot)
└── requirements.txt
```
