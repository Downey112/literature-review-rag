# Literature Review Matrix + RAG Chatbot

[![Tests](https://github.com/Downey112/literature-review-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/Downey112/literature-review-rag/actions/workflows/tests.yml)

A portfolio project: turn a folder of academic papers (PDF/TXT) into a
structured **literature review matrix** and a **retrieval-augmented chatbot**
that answers questions about those papers with source citations.

Built with Streamlit, LangChain, FAISS, two small models on onnxruntime
(all-MiniLM-L6-v2 to find passages, DeBERTa-v3 to check statements), and any
OpenAI-compatible LLM
(default: ILMU `ilmu-glm-5.3`).

## Features

- **LLM-assisted extraction** — eight fields per paper:
  Title, Authors, Year, Journal, Methodology, Results, Limitations, Research Gap
  (plus Volume, Issue, Pages and DOI for references)
  (with a rule-based heuristic fallback if no API key is set). Long papers
  are read from start and end (plus middle passages about limitations), with
  the reference list dropped, so limitations and future work are not missed.
  Files with no paper content (not a paper, or scanned) and duplicates of a
  paper already added are skipped with a message.
- **Your own columns** — choose up to six more columns (Theory, Variables,
  Sample, Country or setting, Dataset, PICO and others) or type your own. The
  AI fills them in the same call as the rest, with the same quotes and checks;
  papers already in the matrix are filled with one click (one AI call each).
  "My notes" stays empty for you (`own_columns.py`).
- **Matrix as a Word table** — landscape A4 with a repeated heading row, split
  into readable parts when there are many columns (`matrix_docx.py`).
- **See it in the paper** — every quote has a "See it on page 5" button that
  shows the real PDF page with the words marked in yellow (`page_images.py`).
- **Retraction warning** — each paper's DOI is looked up in Crossref, which
  includes the Retraction Watch list. A retracted paper gets a red warning with
  a link to the notice; papers that could not be checked are listed as such
  (`paper_facts.py`).
- **Papers you may be missing** — one click compares the reference lists of your
  papers in OpenAlex and lists works that several of them cite but that aren't
  in your matrix, with links and free PDFs where they exist.
- **Literature matrix** — an editable table: click a cell to fix a wrong or
  missing value, and the fix is used in the chat, comparisons and downloads
  for the session ("Undo my edits" restores the extracted values). Cells
  that say `unknown` or come from a failed extraction are flagged for
  checking. Download it as CSV, Excel (.xlsx) or **BibTeX (.bib)** for
  Zotero, Mendeley or LaTeX (missing details are left out, never guessed).
- **APA 7 references** — each paper also gets Volume, Issue, Pages (or
  article number) and DOI, read from the paper or your Mendeley/Zotero
  library and editable in the table. The "APA 7 references" panel lists
  in-text citations by paper No., e.g. (Chong et al., 2023), and an A–Z
  reference list to copy; **APA list** downloads it as Word with italics,
  hanging indents and double spacing. Titles are kept as printed, so change
  them to sentence case yourself if your lecturer asks. Formatting rules
  live in `apa.py` and are tested in `test_apa.py`.
- **No unproven statements** — the LLM must back every Methodology,
  Results, Limitations and Research Gap statement with a word-for-word
  quote, and code finds that quote in the PDF (the page cited is the page
  where it was found). Then the statement itself is checked, twice, by
  something other than the AI that wrote it: a small language model inside
  the app decides whether it follows from the quote (`entail.py`), and rules
  veto changed numbers, lost caution ("may" turned into "does") and invented
  causes (`grounding.py`). If the summary can't be confirmed but the quote is
  really there, the cell shows the paper's own sentence in “quotation marks”
  instead (`source_text.py`). The rest is deleted, and the matrix says
  how many were removed. Limitations and Research Gap hold only what the
  authors state ("Not stated by the authors." otherwise). The quotes show
  under each field in "Read a paper's details" and on an "Evidence" sheet in
  the Excel download. Title, authors, year, journal, volume, pages and DOI
  are kept only if they are printed in the paper's header. A "Check these
  results" box still flags very high scores (98% and above) and results with
  no numbers (`checks.py`).
- **Check my draft** — paste part of your own literature review. Every sentence
  that cites a paper of your matrix, like (Chong et al., 2023) or [2], is
  compared with that paper: found (with the sentence and page), the paper says
  something else, not confirmed, or not in your matrix. It runs inside the app,
  so there is no AI call and nobody sees your text (`draft_check.py`). In a try
  with three full papers it found 29 of 36 true sentences and none of 12 false
  ones.
- **Malay papers** — get the same protection as English ones (`malay.py`).
  You can ask in Malay about any paper; answers are in the language of the
  paper, because a translation could not be checked against it.
- **Measured, not just promised** — on 30 papers it had never seen, the
  checker stopped 86-89% of false test statements and kept 90-93% of true
  ones, against 71-73% and 72-77% for the rules-only version before it. On
  three full papers it showed 35 of the AI's 36 findings (10 of them as the
  paper's own sentence); the old one showed 17. The
  test set, the method and the limits are in
  [benchmark/](benchmark/README.md), and every change must pass it.
- **Continue from a saved matrix** — upload a CSV or Excel matrix downloaded
  from the app earlier and your edited rows come back (duplicates skipped,
  up to 30 rows). The PDFs are not stored, so the chat and comparisons answer
  from the matrix for those papers (`saved_matrix.py`).
- **Scanned PDFs (OCR)** — a PDF with no selectable text gets a "Read with
  OCR" button. OCR (rapidocr, models included in the package) reads up to 12
  pages, the first and last ones, and takes a few minutes (`ocr.py`).
- **Try again** — a PDF that failed can be retried in the same session.
  Uploads are told apart by a content hash, so two files with the same name
  and size no longer clash.
- **Remove a paper** — take a wrong upload out of the matrix and the chat
  index without starting over.
- **RAG chatbot** — every sentence ends with its source, e.g. [No. 2, p. 5]
  (paper No. 2, PDF page 5). Each sentence is checked against the passage
  or paper summary it cites, and sentences they don't support (wrong number,
  missing "not", words not in the source, no source at all) are deleted and
  counted under the answer (`grounding.py`, `citations.py`). Comparisons
  build their table straight from the matrix; the similarities, differences
  and outline bullets get the same sentence check. It answers only
  questions about the uploaded papers, from
  the matrix summaries of every paper plus retrieved passages (spread across
  papers so one long paper can't crowd out the rest), with the source files
  cited; off-topic questions
  get a short refusal. Maths is rendered as LaTeX. Falls back to
  retrieval-only mode (relevant passages, verbatim) if no API key is set.
- **Page-level evidence** — each answer has an "Evidence" panel with the file,
  page number and a short excerpt of every passage it used.
- **Download the chat** — save the session's questions, answers and sources
  as a Word (.docx) document.
- **Compare & outline** — pick papers and aspects (methodology, results,
  limitations, research gap) to get a side-by-side table with citations,
  similarities and differences, backed by retrieved passages; or draft a
  theme-by-theme literature-review outline. One LLM call each, only when
  you press the button; both download as Word (.docx).
- **Open PDF uploads** — anyone can add PDFs, no password (up to 10 PDFs
  per browser session, 20 MB each; nothing is saved).
- **Shared daily AI allowance** — all visitors together can spend up to
  RM 2 a day on the app's AI key (about 20 papers), so open uploads can't
  run up a bill. The sidebar shows how much is left. When it is used up,
  nothing more is sent to the AI: papers wait with a "Try again" button and
  the chat shows matching passages instead. A visitor can carry on with
  their own API key, which stays in their browser session (`budget.py`).
- **Connect Mendeley** — sign in with Mendeley,
  pick a folder and import papers that have a PDF attached (they share the
  10-PDF session limit). Title, authors, year and journal come from Mendeley.
- **Connect Zotero** — sign in with Zotero (or
  paste your own read-only API key), pick a collection and import items whose
  PDF is stored in Zotero (shares the same limit).
- **Study-room background** — a softened photo under a theme-coloured veil.
- **New chat** — start a fresh conversation without losing uploaded papers.
- **Light and dark themes** — follows the system setting.
- **Starts empty** — no sample papers; add your own PDFs.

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

### Daily spending limit (optional settings)

```
DAILY_BUDGET_RM=2          # all visitors together, per day (0 = own keys only)
LLM_PRICE_IN_RM=5.15       # RM per 1 million input tokens
LLM_PRICE_OUT_RM=16.05     # RM per 1 million output tokens
```

The defaults are the ILMU prices for `ilmu-glm-5.3` read on 25 December 2026
([price list](https://docs.ilmu.ai/docs/models/pricing.md)); change them if you use
another model. Each call's likely cost is set aside before it is sent and replaced
by the real cost from the reply. The count starts again at midnight (Malaysia
time) and whenever the app restarts, so treat it as a brake, not as accounting.

### OpenAlex key (optional)

"Papers you may be missing" works without a key. If many people use the app, a
free key from https://openalex.org raises the daily limit: `OPENALEX_API_KEY=...`

### Connect Mendeley (optional)

1. Register an app at https://dev.mendeley.com/myapps.html.
2. Set its redirect URL to the address the app runs at, e.g.
   `https://luqman-literature-review-rag.streamlit.app/` (or
   `http://localhost:8501/` locally; use a second Mendeley app if one app
   can't hold both).
3. Add three more values to `.env` or Streamlit Secrets:

```
MENDELEY_CLIENT_ID=your_client_id
MENDELEY_CLIENT_SECRET=your_client_secret
MENDELEY_REDIRECT_URI=https://luqman-literature-review-rag.streamlit.app/
```

The Mendeley section only appears when all three are set.
The sign-in lasts for the browser session only, and imported PDFs
are not saved.

### Connect Zotero (optional)

**Sign in with Zotero** works like the Mendeley button:

1. Register an app at https://www.zotero.org/oauth/apps.
2. Set its callback URL to where this app runs, for example
   `https://luqman-literature-review-rag.streamlit.app/`.
3. Add to `.env` or Streamlit Secrets:

```
ZOTERO_CLIENT_KEY=your_client_key
ZOTERO_CLIENT_SECRET=your_client_secret
ZOTERO_REDIRECT_URI=https://luqman-literature-review-rag.streamlit.app/
```

`ZOTERO_REDIRECT_URI` falls back to `MENDELEY_REDIRECT_URI` when it is empty.
Sign-in asks Zotero for a read-only key to the user's own library (no notes,
no write, no groups). The key is kept in the browser session only and is
deleted from the user's Zotero account when they press **Disconnect Zotero**.
If they just close the tab, the key stays listed at
https://www.zotero.org/settings/keys, where they can delete it.

Without these secrets (or under **Use an API key instead**), each user can
paste their own key:

1. Create a key at https://www.zotero.org/settings/keys/new with
   **Allow library access** ticked (read-only is enough).
2. Paste it under **Connect Zotero**.

Keys are sent only to `api.zotero.org`: PDF downloads follow Zotero's redirect
to its file storage without the key. Only PDFs stored in Zotero's own storage
can be imported; linked files and WebDAV storage are not reachable through the
Zotero API.

## Usage

```bash
# 1. Build the matrix + vector store from data/*.pdf|*.txt
python build_matrix.py

# 2. Launch the website
streamlit run streamlit_app.py
```

On Streamlit Community Cloud, put the same variables in the app's
**Settings → Secrets** instead of `.env`.

## Keeping the app awake

Streamlit Community Cloud sleeps an app after 12 hours with no visitors. The
`Keep Streamlit app awake` workflow (`.github/workflows/keep-awake.yml`) opens the
live app in headless Chromium every 4 hours with `scripts/keep_awake.py`, clicks
"Yes, get this app back up!" if it was asleep, and fails (GitHub emails you) if the
app doesn't load. It also re-enables itself each run so GitHub's 60-day inactivity
rule doesn't switch the schedule off. Run it by hand from the Actions tab.

## Tests

```bash
pip install pytest
pytest
```

The tests need no key and no internet. `test_app.py` runs the real app with a
pretend AI: it uploads small PDFs, asks questions and uses up the allowance.

## Project layout

```
├── static/study-room.jpg     # background photo (see Credits)
├── data/                     # optional input papers for build_matrix.py (empty)
├── output/literature_matrix.csv   # generated by build_matrix.py (optional)
├── vectorstore/              # FAISS index from build_matrix.py (optional)
├── build_matrix.py           # extraction + CSV + vector store pipeline
├── grounding.py              # checks every statement against the PDF text
├── entail.py                 # the small model that helps with that check
├── source_text.py            # finds a quote and the whole sentence around it
├── malay.py                  # Malay words for the rules
├── embed.py                  # the small model that finds passages
├── onnx_models.py            # downloads and opens both
├── benchmark/                # how good the check is, and the test set
├── budget.py                 # daily spending limit shared by all visitors
├── own_columns.py            # the columns a visitor adds
├── page_images.py            # PDF pages with the quotes marked
├── draft_check.py            # compares a visitor's own text with the papers
├── paper_facts.py            # retractions (Crossref) and shared references (OpenAlex)
├── matrix_docx.py            # the matrix as a Word table
├── streamlit_app.py          # the website (matrix + chatbot)
└── requirements.txt
```

## Credits

Background photo: [“NTU Main Library 24-Hour Study Room”](https://commons.wikimedia.org/wiki/File:NTU_Main_Library_24-Hour_Study_Room.jpg)
by midnightbreakfastcafe, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)
(resized and blurred).

## Licence

[MIT](LICENSE) for the code. The background photo keeps its own licence (see Credits).
