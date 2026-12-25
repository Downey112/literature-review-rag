"""Tests for retraction warnings and shared references (paper_facts.py)."""

from types import SimpleNamespace

import pytest
import requests

import paper_facts
from conftest import Paper
from paper_facts import check_all, notices, shared_references, valid_doi

NOTICES = [
    {"type": "correction", "DOI": "10.1000/c", "updated": {"date-parts": [[2004, 3, 6]]}},
    {"type": "retraction", "DOI": "10.1000/notice", "updated": {"date-parts": [[2010, 2, 6]]}},
]


def crossref(**papers):
    """Crossref knows these papers: name -> its notices."""
    def answer(url, params):
        asked = [f.split("doi:10.1000/")[1] for f in params["filter"].split(",")]
        return 200, {"message": {"items": [
            {"DOI": f"10.1000/{n.upper()}", **({"updated-by": papers[n]} if papers[n] else {})}
            for n in asked if n in papers
        ]}}
    return answer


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
    ("10.1/x|10.2/y", ""), ("(10.1000/x).", "10.1000/x"), ("10.1234/study(2024)", "10.1234/study(2024)"),
])
def test_valid_doi(text, doi):
    assert valid_doi(text) == doi


# --- retractions ---------------------------------------------------------------
def test_a_retraction_is_found_and_a_correction_is_not_an_alarm(monkeypatch):
    calls = database(monkeypatch, crossref(bad=NOTICES, fine=[], fixed=NOTICES[:1]))
    found = notices(["10.1000/bad", "10.1000/fine", "10.1000/fixed", "10.1000/not-there"])
    assert found == {
        "10.1000/bad": [{"what": "was retracted", "kind": "retraction", "date": "2010-02-06", "doi": "10.1000/notice"}],
        "10.1000/fine": [], "10.1000/fixed": [],
    }
    assert len(calls) == 1  # one question for all


@pytest.mark.parametrize("reply", [(503, None), (200, {}), (200, {"message": None}), requests.ConnectionError()])
def test_unknown_is_never_an_all_clear(monkeypatch, reply):
    database(monkeypatch, lambda url, params: reply)
    assert check_all(["10.1000/x", "", "10.1000/x"], store={}) == {"10.1000/x": None}


def test_answers_are_remembered_and_failures_asked_again_later(monkeypatch):
    calls = database(monkeypatch, crossref(good=NOTICES))
    store, clock = {}, [0]
    for seconds, expected in ((0, 1), (60, 1), (700, 2), (90_000, 3)):
        clock[0] = 1_000_000 + seconds
        check_all(["10.1000/good", "10.1000/unknown"], store, now=lambda: clock[0])
        assert len(calls) == expected
    assert "unknown" in calls[1][1]["filter"] and "good" not in calls[1][1]["filter"]


def test_a_failure_never_replaces_another_visitors_answer(monkeypatch):
    store = {}

    def slow(url, params):
        store["10.1000/x"] = (paper_facts.time.time(), [{"what": "was retracted"}])
        return 503, None

    database(monkeypatch, slow)
    assert check_all(["10.1000/x"], store)["10.1000/x"] == [{"what": "was retracted"}]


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
    database(monkeypatch, crossref(a=NOTICES))
    app.papers(SLEEP, APPS).run().upload(SLEEP, APPS)
    assert "Sleep and exam scores" in app.text("error") and "was retracted (2010-02-06)" in app.text("error")
    assert "No. 2" in app.text("caption")  # could not be checked


def test_a_title_can_not_put_a_link_in_the_warning(app, monkeypatch):
    database(monkeypatch, crossref(a=NOTICES))
    trap = WithDoi("Read [the notice](https://bad.example) first", "10.1000/a")
    app.papers(trap).run().upload(trap)
    assert "](https://bad.example)" not in app.text("error")
    assert "https://doi.org/10.1000/notice" in app.text("error")


def test_the_app_lists_papers_you_may_be_missing(app, monkeypatch):
    database(monkeypatch, lambda url, params: openalex(url, params) if "openalex" in url else crossref(a=[], b=[])(url, params))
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
