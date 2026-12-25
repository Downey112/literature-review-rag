"""Tests for checking a visitor's own text against the papers it cites."""

import numpy as np
import pytest

from conftest import Paper as FakePaper
from conftest import word_judge
from draft_check import Paper, check_draft, citations, paper_sentences, split_draft, without_citations

CHONG = Paper(1, ["Chong", "Rahman"], "2023")
KHAN = Paper(2, ["Khan"], "2020")
MUNOZ = Paper(3, ["Muñoz"], "2023")
PAPERS = [CHONG, KHAN, MUNOZ]


# --- who is cited -----------------------------------------------------------
@pytest.mark.parametrize("sentence,here,missing", [
    ("Sleep helps (Chong et al., 2023).", [1], []),
    ("Sleep helps (Khan, 2020; Chong & Rahman, 2023, p. 4).", [2, 1], []),
    ("Chong et al. (2023) showed that sleep helps.", [1], []),
    ("Menurut Chong dan rakan-rakan (2023), tidur membantu.", [1], []),
    ("Sleep helps (e.g., Munoz, 2023).", [3], []),
    ("Sleep helps [2], and so does tea [1-3].", [2, 1, 3], []),
    ("Sleep helps (Chong et al., 2021).", [], ["Chong, 2021"]),
    ("Sleep helps (Smith, 2019; Khan, 2020) [9].", [2], ["Smith, 2019", "[9]"]),
    ("Rahman (2023) is only the second author.", [], ["Rahman, 2023"]),
    ("The survey ran from March (2023) to May.", [], ["March, 2023"]),
    ("Nothing is cited here in 2023.", [], []),
])
def test_citations(sentence, here, missing):
    found, absent = citations(sentence, PAPERS)
    assert ([p.number for p in found], absent) == (here, missing)


@pytest.mark.parametrize("sentence,bare", [
    ("Sleep helps (Chong et al., 2023).", "Sleep helps."),
    ("Chong et al. (2023) showed that sleep helps [1].", "The authors showed that sleep helps."),
    ("According to Khan (2020), sleep helps.", "Sleep helps."),
])
def test_without_citations(sentence, bare):
    assert without_citations(sentence) == bare


def test_the_draft_is_split_into_sentences_not_at_et_al():
    text = "Sleep helps (Chong et al. 2023). It is\ncheap.\n\nTea helps too, i.e. green tea."
    assert split_draft(text) == ["Sleep helps (Chong et al. 2023).", "It is cheap.", "Tea helps too, i.e. green tea."]


def test_the_reference_list_and_section_lines_are_left_out():
    pages = [(1, "2.1 Method\nWe surveyed 120 nurses in two hospitals."),
             (2, "They slept well after the training week.\nReferences\nSleep improves the memory of nurses in hospitals. Nature.")]
    assert paper_sentences(pages) == [(1, "We surveyed 120 nurses in two hospitals."), (2, "They slept well after the training week.")]


# --- what the paper says --------------------------------------------------------
class SameWords:
    """Texts with the same words get similar vectors."""
    words = "sleep nurses surveyed hospitals training scores tea improved 120".split()

    def embed_documents(self, texts):
        rows = np.array([[float(w in t.lower()) for w in self.words] + [0.1] for t in texts])
        return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).tolist()


def ready(paper, *sentences):
    paper.sentences = [(n, s) for n, s in enumerate(sentences, start=1)]
    paper.vectors = np.array(SameWords().embed_documents(list(sentences)))
    return paper


def test_each_sentence_gets_its_verdict():
    ready(CHONG, "The training improved the scores.", "Nurses were surveyed in hospitals.", "The tea did not help.")
    KHAN.sentences = []
    judge = lambda premise, said: (0.0, 0.99) if "tea did not" in premise and "tea" in said.lower() else word_judge(premise, said)  # noqa: E731
    text = ("The training improved scores (Chong et al., 2023). The tea did help (Chong et al., 2023). "
            "Doctors were surveyed abroad (Chong et al., 2023). It is old (Khan, 2020). "
            "Milk helps (Smith, 2019). Studies show that nurses need more sleep today. Hello there.")
    found = [(f.verdict, f.paper, f.page) for f in check_draft(text, [CHONG, KHAN], SameWords(), judge)]
    assert found == [("found", 1, 1), ("different", 1, 3), ("not_found", 1, 2), ("no_text", 2, None),
                     ("not_here", None, None), ("no_source", None, None)]


# --- in the app ------------------------------------------------------------------
SLEEP = FakePaper("Sleep and exam scores")
DRAFT = ("Students who planned their week scored 8 points higher in the final test (Rahman & Chong, 2024). "
         "The sample had 950 teachers (Rahman & Chong, 2024). Music helps as well (Tan, 2018).")


def test_the_app_checks_a_draft_without_any_ai_call(app):
    app.papers(SLEEP).run().upload(SLEEP)
    calls = len(app.calls)
    app.find("text_area", "Your text").input(DRAFT)
    app.run().click("Check my draft")
    shown = app.text("markdown")
    assert "**1 of 2** cited sentences were found" in shown
    assert "nowhere in the paper: 950" in shown and "Missing: Tan, 2018" in shown
    assert len(app.calls) == calls
    assert [e.label.split(" (")[0] for e in app.at.expander if "(" in e.label][-3:] == [
        "Not confirmed: check these yourself", "Cited, but not in your matrix", "Found in the paper"]


def test_the_app_asks_for_pdfs_first(app):
    app.run()
    assert "Add the PDFs you cite first" in app.text("info")
