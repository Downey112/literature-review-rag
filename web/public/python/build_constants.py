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

CITATION_FIELDS = ["Volume", "Issue", "Pages", "DOI"]

EXTRACTION_PROMPT = """You are a research assistant. From the following scientific paper text, extract
exactly these 12 keys:
Title, Authors, Year, Journal, Volume, Issue, Pages, DOI,
Methodology, Results, Limitations, Research Gap.

Every statement you give is checked by code against the paper, and any
statement whose quote is not found word for word in the paper is deleted.
So only report what the paper itself says.

Methodology, Results, Limitations and Research Gap are each a JSON list of
1-4 objects: {{"claim": "...", "quote": "...", "page": N}}.
- "quote" is copied character for character from ONE place in the paper:
  8-40 consecutive words, no ellipses (...), no changes, no joining of two
  places. Do not fix spelling or spacing.
- "page" is the number of the "[Page N]" marker the quote sits under (1 if
  there are no markers).
- "claim" restates the quote closely, in the paper's own words, in one
  sentence. Copy every number exactly as it appears in the quote. Add
  nothing that the quote does not say.
- Limitations: only limitations the authors themselves state.
- Research Gap: only future work, open questions or gaps the authors
  themselves state.
- If the authors state no limitations or no future work, return [] for that
  key. Never infer, never use general knowledge, never fill a gap yourself.
- If the paper is a review or survey, Methodology is how the literature was
  searched and selected, Results are the review's main findings, and
  Limitations and Research Gap are the gaps the review itself states.

The text may be the start and the end of a long paper, with passages from
the middle that mention limitations or future work, joined by
"[... part of the paper omitted ...]" markers. Limitations and future work
are usually near the end.

Title, Authors, Year and Journal are strings copied from the paper. Journal
is the journal or conference name only, without volume, issue or pages.
Volume, Issue and Pages are the printed publication details from the
paper's header, footer or first page; Pages is the article's printed page
range, for example "1-22", not the PDF page markers or a page count. Some
journals print an article number instead of a page range (for example
"Algorithms 2024, 17, 231" or "Article 104512"); then Pages is that article
number, for example "231". Never invent a range. DOI is the bare DOI,
for example "10.3390/a17060231", without https://doi.org/ or "doi:". Use ""
(an empty string), not "unknown", for Volume, Issue, Pages or DOI when the
paper does not show them. Use "unknown" for a Title, Authors, Year or
Journal the paper does not show.

If the document is not a research paper at all (for example an invoice,
policy, letter or form), return "unknown" for Title, Authors, Year and
Journal, "" for Volume, Issue, Pages and DOI, and [] for the other four.

Return ONLY a valid JSON object with those 12 keys. In claims, write maths
with plain Unicode symbols, not LaTeX: β₁ = 0.9, O(1/√T), x², ≤, ≥, ≈.

--- PAPER TEXT START ---
{paper_text}
--- PAPER TEXT END ---

JSON:
"""
