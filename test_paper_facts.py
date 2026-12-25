"""Tests for retraction warnings and shared references (paper_facts.py)."""

from types import SimpleNamespace

import pytest
import requests

import paper_facts
from conftest import Paper
from paper_facts import check_all, notices, shared_references, valid_doi

RETRACTED = {"message": {"updated-by": [
    {"type": "correction", "DOI": "10.1/c", "updated": {"date-parts": [[2004, 3, 6]]}},
    {"type": "retraction", "DOI": "10.1/notice", "updated": {"date-parts": [[2010, 2, 6]]}},
]}}


def database(monkeypatch, answer):
    """answer(url, params) -> (status, json) or an exception. Returns the calls."""
    calls = []

    def get(url, params=None, headers=None, timeout=None, **kwargs):
        calls.append((url, params or {}))
        result = answer(url, params or {})
        if isinstance(result, Exception):
            raise result
        return SimpleNamespace(status_code=result[0], json=lambda: result[1])

    monkeypatch.setattr(requests, "get", get)
    return calls


@pytest.mark.parametrize("text,doi", [
    ("https://doi.org/10.1016/S0140-6736(97)11096-0", "10.1016/s0140-6736(97)11096-0"),
    ("doi: 10.3390/a17060231.", "10.3390/a17060231"), ("unknown", ""), (None, ""),
    ("10.1/x|10.2/y", ""),
])
def test_valid_doi(text, doi):
    assert valid_doi(text) == doi


# --- retractions ---------------------------------------------------------------
def test_a_retraction_is_found_and_a_correction_is_not_an_alarm(monkeypatch):
    database(monkeypatch, lambda url, params: (200, RETRACTED))
    (notice,) = notices("10.1000/x")
    assert notice == {"what": "was retracted", "kind": "retraction", "date": "2010-02-06", "doi": "10.1/notice"}


def test_unknown_is_never_an_all_clear(monkeypatch):
    replies = {"none": (200, {"message": {}}), "arxiv": (404, None), "down": (503, None), "gone": requests.ConnectionError()}
    database(monkeypatch, lambda url, params: replies[url.rsplit("/", 1)[1]])
    found = check_all([f"10.1000/{name}" for name in replies], store={})
    assert found == {"10.1000/none": [], "10.1000/arxiv": None, "10.1000/down": None, "10.1000/gone": None}


def test_answers_are_remembered_and_failures_asked_again_later(monkeypatch):
    calls = database(monkeypatch, lambda url, params: (200, RETRACTED) if "good" in url else (503, None))
    store, clock = {}, [1_000_000]
    dois = ["10.1000/good", "10.1000/bad"]
    for seconds, expected in ((0, 2), (60, 2), (700, 3), (90_000, 5)):
        clock[0] = 1_000_000 + seconds
        check_all(dois, store, now=lambda: clock[0])
        assert len(calls) == expected


# --- papers you may be missing ----------------------------------------------------
def openalex(url, params):
    if params["filter"].startswith("doi:"):
        return 200, {"results": [
            {"id": "W1", "doi": "https://doi.org/10.1000/a", "referenced_works": ["W7", "W8", "W9", "W2"]},
            {"id": "W2", "doi": "https://doi.org/10.1000/b", "referenced_works": ["W7", "W8", "W1"]},
            {"id": "W3", "doi": "https://doi.org/10.1000/c", "referenced_works": ["W7", "W5"]},
        ]}
    names = {"W7": ("Attention <i>matters</i>", 90), "W8": ("Already here", 5000), "W2": ("B", 1)}
    asked = params["filter"].split(":")[1].split("|")
    return 200, {"results": [
        {"id": w, "doi": None, "title": names[w][0], "publication_year": 2017, "cited_by_count": names[w][1],
         "authorships": [{"author": {"display_name": f"Author {n}"}} for n in range(5)], "best_oa_location": None}
        for w in asked if w in names]}


PAPERS = {1: {"doi": "10.1000/a", "title": "A"}, 2: {"doi": "10.1000/b", "title": "B"},
          3: {"doi": "10.1000/c", "title": "C"}, 4: {"doi": "", "title": "Already here!"}}


def test_works_several_papers_cite_come_first_and_known_ones_are_left_out(monkeypatch):
    database(monkeypatch, openalex)
    result = shared_references(PAPERS)
    assert result["known"] == 3
    (work,) = result["works"]
    assert work["title"] == "Attention matters" and work["cited_by"] == [1, 2, 3]
    assert work["authors"] == "Author 0, Author 1, Author 2 et al."


def test_one_paper_is_not_enough_and_costs_no_question(monkeypatch):
    calls = database(monkeypatch, openalex)
    assert shared_references({1: PAPERS[1], 4: PAPERS[4]}) == {"known": 1, "works": []}
    assert calls == []


def test_a_busy_database_is_an_error_not_an_empty_list(monkeypatch):
    database(monkeypatch, lambda url, params: (429, None))
    with pytest.raises(paper_facts.LookupFailed):
        shared_references(PAPERS)


# --- in the app ------------------------------------------------------------------
class WithDoi(Paper):
    def __init__(self, title, doi):
        super().__init__(title)
        self.doi = doi

    def pdf(self):
        from conftest import make_pdf
        return make_pdf([self.title, self.authors, f"Journal of Student Learning, {self.year}", f"https://doi.org/{self.doi}",
                         self.said["Methodology"]], [self.said[f] for f in ("Results", "Limitations", "Research Gap")])

    def extraction(self):
        return {**super().extraction(), "DOI": self.doi}


SLEEP, APPS = WithDoi("Sleep and exam scores", "10.1000/a"), WithDoi("Study apps in first year courses", "10.1000/b")


def test_the_app_warns_about_a_retracted_paper(app, monkeypatch):
    database(monkeypatch, lambda url, params: (200, RETRACTED) if url.endswith("/a") else (404, None))
    app.papers(SLEEP, APPS).run().upload(SLEEP, APPS)
    assert "Sleep and exam scores" in app.text("error") and "was retracted (2010-02-06)" in app.text("error")
    assert "No. 2" in app.text("caption")  # could not be checked


def test_the_app_lists_papers_you_may_be_missing(app, monkeypatch):
    database(monkeypatch, lambda url, params: openalex(url, params) if "openalex" in url else (200, {"message": {}}))
    app.papers(SLEEP, APPS).run().upload(SLEEP, APPS)
    app.click("Look for papers you may be missing")
    tables = [t.value for t in app.at.dataframe if "Cited by your papers" in t.value.columns]
    assert tables[0]["Title"].tolist()[0] == "Already here"
    assert tables[0]["Cited by your papers"].tolist()[0] == "No. 1, 2"


def test_the_app_says_when_the_database_is_busy(app, monkeypatch):
    database(monkeypatch, lambda url, params: (429, None))
    app.papers(SLEEP, APPS).run().upload(SLEEP, APPS)
    app.click("Look for papers you may be missing")
    assert "did not answer" in app.text("warning")
