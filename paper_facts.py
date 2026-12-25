"""
paper_facts.py
--------------
What public databases know about the papers in the matrix:

- Crossref: was a paper retracted? (It includes the Retraction Watch list.)
- OpenAlex: which works do several of these papers cite, that aren't in the
  matrix yet?

Only DOIs are sent. No Streamlit; everything that can fail returns "unknown"
instead of an all-clear.
"""

import re
import time
from collections import Counter

import requests

AGENT = {"User-Agent": "literature-matrix/1.0"}
TIMEOUT = 12  # seconds
PER_QUESTION = 40
MAX_REMEMBERED = 5000
TRY_AGAIN_AFTER = 600  # seconds until an unanswered DOI is asked again
KEEP_FOR = 24 * 3600

# Notices that change whether a paper may be used as evidence.
SERIOUS = {
    "retraction": "was retracted",
    "withdrawal": "was withdrawn",
    "removal": "was removed by the publisher",
    "partial_retraction": "was partly retracted",
    "expression_of_concern": "has an expression of concern from the journal",
}
MIN_SHARED = 2
MAX_SUGGESTIONS = 10


class LookupFailed(Exception):
    """The database gave no usable answer."""


def valid_doi(text) -> str:
    """The bare DOI in lower case, or "" if it doesn't look like one."""
    match = re.search(r"10\.\d{4,9}/[^\s\"<>|]{1,200}", str(text or ""))
    doi = match.group(0).rstrip(".,;:]") if match else ""
    while doi.endswith(")") and doi.count(")") > doi.count("("):
        doi = doi[:-1].rstrip(".,;:")  # "(10.1000/x)" but "10.1016/S0140-6736(97)11096-0"
    return doi.lower()


def _ask(url: str, **params) -> dict | None:
    """The JSON answer, or None if the database doesn't know the item."""
    try:
        reply = requests.get(url, params=params, headers=AGENT, timeout=TIMEOUT)
        if reply.status_code == 404:
            return None
        if reply.status_code != 200:
            raise LookupFailed(f"HTTP {reply.status_code}")
        return reply.json()
    except (requests.RequestException, ValueError) as exc:
        raise LookupFailed(type(exc).__name__) from exc


# ---------------------------------------------------------------------------
# Retractions
# ---------------------------------------------------------------------------
def _date(update: dict) -> str:
    parts = ((update.get("updated") or {}).get("date-parts") or [[]])[0]
    return "-".join(f"{int(p):02d}" for p in parts if p) if parts else ""


def notices(dois: list[str]) -> dict[str, list[dict]]:
    """{doi: serious notices, newest first} for the papers Crossref has; a paper
    that is missing from the answer could not be checked. Raises LookupFailed."""
    # One question for all of them: Crossref limits how many can be asked at once.
    # A comma separates filters, so a DOI with one in it can't be asked for.
    wanted = [d for d in dois if "," not in d]
    found = {}
    for start in range(0, len(wanted), PER_QUESTION):
        batch = wanted[start : start + PER_QUESTION]
        answer = _ask(
            "https://api.crossref.org/works",
            filter=",".join(f"doi:{d}" for d in batch),
            select="DOI,updated-by",
            rows=PER_QUESTION,
        )
        items = ((answer or {}).get("message") or {}).get("items")
        if not isinstance(items, list):
            raise LookupFailed("unexpected answer")
        for item in items:
            doi = str(item.get("DOI", "")).lower()
            if doi in batch:
                found[doi] = sorted(
                    (
                        {
                            "what": SERIOUS[u["type"]],
                            "kind": u["type"],
                            "date": _date(u),
                            "doi": valid_doi(u.get("DOI")),
                        }
                        for u in item.get("updated-by") or []
                        if u.get("type") in SERIOUS
                    ),
                    key=lambda n: n["date"],
                    reverse=True,
                )
    return found


def check_all(dois, store: dict, now=time.time) -> dict[str, list[dict] | None]:
    """{doi: notices, or None if it could not be checked}. store remembers answers
    between calls and visitors: {doi: (when, answer)}."""
    dois = [d for d in dict.fromkeys(dois) if d]

    def fresh(doi):
        when, answer = store.get(doi, (0, None))
        return now() - when < (TRY_AGAIN_AFTER if answer is None else KEEP_FOR)

    todo = [d for d in dois if not fresh(d)]
    if todo:
        try:
            found = notices(todo)
        except LookupFailed:
            found = {}
        for doi in todo:
            answer = found.get(doi)
            # Another visitor's good answer is worth more than this failure.
            if answer is not None or not (doi in store and fresh(doi)):
                store[doi] = (now(), answer)
        for old in list(store)[: max(0, len(store) - MAX_REMEMBERED)]:
            store.pop(old, None)
    return {doi: store.get(doi, (0, None))[1] for doi in dois}


# ---------------------------------------------------------------------------
# Papers you may be missing
# ---------------------------------------------------------------------------
def _openalex(filters: str, fields: str, key: str | None) -> list[dict]:
    extra = {"api_key": key} if key else {}
    answer = _ask(
        "https://api.openalex.org/works",
        filter=filters, select=fields, **{"per-page": 50}, **extra,
    )
    return (answer or {}).get("results") or []


def _plain(title) -> str:
    return " ".join(re.sub(r"</?[a-zA-Z][^>]*>", " ", str(title or "")).split())


def _same_title(title) -> str:
    return re.sub(r"[\W_]", "", str(title).casefold())


def shared_references(papers: dict[int, dict], key: str | None = None) -> dict:
    """papers: {No.: {"doi", "title"}}. Returns {"known": how many papers OpenAlex
    has references for, "works": [...]}, works cited by at least two of them and
    not in the matrix, the most shared ones first. Raises LookupFailed."""
    by_doi = {p["doi"]: number for number, p in papers.items() if p["doi"]}
    if len(by_doi) < MIN_SHARED:
        return {"known": len(by_doi), "works": []}
    mine = _openalex("doi:" + "|".join(by_doi), "id,doi,referenced_works", key)
    cited_by: dict[str, set[int]] = {}
    known = 0
    for work in mine:
        number = by_doi.get(valid_doi(work.get("doi")))
        references = work.get("referenced_works") or []
        if number is None or not references:
            continue
        known += 1
        for reference in references:
            cited_by.setdefault(reference, set()).add(number)
    for work in mine:
        cited_by.pop(work.get("id"), None)
    shared = Counter({w: len(n) for w, n in cited_by.items() if len(n) >= MIN_SHARED})
    if not shared:
        return {"known": known, "works": []}

    ids = [work.rsplit("/", 1)[-1] for work, _ in shared.most_common(50)]
    found = _openalex(
        "openalex_id:" + "|".join(ids),
        "id,doi,title,publication_year,authorships,cited_by_count,best_oa_location", key,
    )
    have = {_same_title(p["title"]) for p in papers.values()} - {""}
    works = []
    for work in found:
        title = _plain(work.get("title"))
        if not title or _same_title(title) in have or valid_doi(work.get("doi")) in by_doi:
            continue
        names = [((a or {}).get("author") or {}).get("display_name") for a in work.get("authorships") or []]
        names = [n for n in names if n]
        works.append({
            "title": title,
            "authors": ", ".join(names[:3]) + (" et al." if len(names) > 3 else ""),
            "year": work.get("publication_year"),
            "cited_by": sorted(cited_by.get(work.get("id"), ())),
            "citations": work.get("cited_by_count") or 0,
            "link": work.get("doi") or work.get("id"),
            "pdf": (work.get("best_oa_location") or {}).get("pdf_url"),
        })
    works.sort(key=lambda w: (-len(w["cited_by"]), -w["citations"]))
    return {"known": known, "works": works[:MAX_SUGGESTIONS]}
