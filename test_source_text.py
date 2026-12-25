"""Tests for finding a quote and its whole sentence in PDF text (source_text.py)."""

import time

import pytest

from entail import tidy
from grounding import verify_answer, verify_extraction
from source_text import clean, own_words, page_around, sentence_around, span_of, whole_sentences

PAGE = """4.3 SWAG
The Situations With Adversarial Generations dataset contains 113k examples [12]. It
obtains new state-of-the-art results on eleven tasks, including pushing the score to
80.5% (7.7% abso-
lute improvement). Both
BERTBASE and BERTLARGE outperform all systems, e.g. ELMo et al. on this task.8 We did
not find that dropout improved the final accuracy of the model
Results
Fine-tuning runs for 3 epochs."""


def test_span_ignores_spacing_hyphens_and_quotation_marks():
    start, end = span_of("a “pre-\ntrained” model wins", '"pretrained" model')
    assert "a “pre-\ntrained” model wins"[start:end] == "pre-\ntrained” model"
    assert span_of("something else", "pretrained model") is None


@pytest.mark.parametrize(
    "quote,sentence,before",
    [
        ("pushing the score to 80.5%",
         "It obtains new state-of-the-art results on eleven tasks, including pushing the score to "
         "80.5% (7.7% absolute improvement).",
         "The Situations With Adversarial Generations dataset contains 113k examples [12]."),
        # "Both" ends a line but is no heading; "e.g." and "et al." end no sentence
        ("BERTLARGE outperform all systems",
         "Both BERTBASE and BERTLARGE outperform all systems, e.g. ELMo et al. on this task.8",
         "It obtains new state-of-the-art results on eleven tasks, including pushing the score to "
         "80.5% (7.7% absolute improvement)."),
        ("dataset contains 113k examples",
         "The Situations With Adversarial Generations dataset contains 113k examples [12].", ""),
    ],
)
def test_the_whole_sentence_and_the_one_before(quote, sentence, before):
    assert sentence_around(PAGE, quote) == (sentence, before)


def test_own_words_never_cut_off_a_not():
    assert own_words(PAGE, "dropout improved the final accuracy").startswith("We did not find that dropout")


def test_very_long_sentences_and_tables_are_not_shown():
    # Showing only part of it could leave out what matters.
    long = "There is no evidence that the drug works " + "in this very large group of patients " * 15 + "at all."
    assert own_words(long, "the drug works in this very large group") is None
    assert own_words("base 6 512 2048 8 64 64 0.1 0.1 100K 4.92 25.8 65.", "512 2048 8 64 64") is None


def test_captions_are_not_shown_as_findings():
    text = "It is known. Table A1. Variance Inflation Factor of all the variables (VIF). We used it."
    assert own_words(text, "Variance Inflation Factor of all the variables") is None
    text = "The scores are shown in Table 3. The model reached the best score of all."
    assert own_words(text, "reached the best score") == "The model reached the best score of all."


def test_a_short_line_above_a_capital_letter_is_not_a_heading():
    text = "We found no evidence that\nAspirin reduced mortality in older patients."
    assert own_words(text, "Aspirin reduced mortality in older patients.").startswith("We found no evidence")
    text = "2.1 Main outcomes\nResults\nAspirin reduced mortality in older patients."
    assert own_words(text, "reduced mortality in older patients") == "Aspirin reduced mortality in older patients."


@pytest.mark.parametrize(
    "text,quote",
    [("The error was 1.5 percent.", "15 percent"), ("The change was −5 percent.", "was 5 percent"),
     ("The result was p > 0.05.", "p < 0.05")],
)
def test_numbers_and_signs_must_be_the_same(text, quote):
    assert span_of(text, quote) is None


def test_the_right_one_of_two_similar_sentences():
    text = "The error was 1.5 percent of all. The error was 15 percent of these."
    assert own_words(text, "The error was 15 percent") == "The error was 15 percent of these."


def test_a_sentence_that_runs_over_the_page_break():
    pages = [(4, "It is known. The treatment improved"), (5, "recovery in older patients. Next.")]
    text = page_around(pages, 4, "The treatment improved")
    assert own_words(text, "The treatment improved") == "The treatment improved recovery in older patients."
    # A page header in between: the sentence can't be completed, so it isn't shown.
    pages[1] = (5, "PLOS ONE March 2025\nrecovery in older patients.")
    assert own_words(page_around(pages, 4, "The treatment improved"), "The treatment improved") is None


def test_search_passages_are_cut_at_whole_sentences():
    page = "It is old. We found no evidence that Aspirin reduced mortality at all. The end."
    assert whole_sentences(page, "Aspirin reduced mortality") == (
        "We found no evidence that Aspirin reduced mortality at all. "
    )
    # Page unknown: the first piece may be cut off, so it doesn't count.
    assert whole_sentences("", "Aspirin reduced mortality. It is safe.") == "It is safe."


def test_odd_pages_do_not_hang():
    start = time.time()
    clean("a-" + "\n" * 30_000 + "!")
    tidy("(p. " * 30_000)
    own_words("word " * 60_000, "word word word")
    assert time.time() - start < 5


# --- in the matrix and the chat ----------------------------------------------
NO = lambda premise, statement: (0.0, 0.0)  # noqa: E731


def test_the_matrix_shows_the_papers_sentence_instead_of_dropping_the_claim():
    raw = {"Results": [{"claim": "The system wins everywhere.", "quote": "pushing the score to 80.5% (7.7% absolute improvement)", "page": 1}]}
    fields, evidence, removed = verify_extraction(raw, [(1, PAGE)], judge=NO, quote_instead=True)
    assert fields["Results"].startswith("“It obtains new state-of-the-art results on eleven tasks")
    assert fields["Results"].endswith("(7.7% absolute improvement)” (p. 1).")
    assert evidence["Results"][0]["own_words"] and not removed


def test_a_quote_that_is_not_in_the_paper_is_still_removed():
    raw = {"Results": [{"claim": "It wins.", "quote": "our system beats every other system on earth", "page": 1}]}
    fields, _, removed = verify_extraction(raw, [(1, PAGE)], judge=NO, quote_instead=True)
    assert removed == {"Results": 1} and "earth" not in fields["Results"]


def test_the_same_sentence_is_shown_once():
    item = {"quote": "obtains new state-of-the-art results on eleven tasks", "page": 1}
    raw = {"Results": [{"claim": "It wins.", **item}, {"claim": "It is great.", **item}]}
    fields, _, _ = verify_extraction(raw, [(1, PAGE)], judge=NO, quote_instead=True)
    assert fields["Results"].count("“") == 1


PASSAGE = "The survey reached 120 nurses in two hospitals. Coaching did not reduce burnout among the nurses."


def test_the_chat_quotes_the_passage_when_a_sentence_can_not_be_proven():
    shown, removed = verify_answer(
        "- Coaching reduced burnout among nurses [E1].", {"E1": PASSAGE}, 1, judge=NO, quote_instead=True
    )
    assert shown == "- “Coaching did not reduce burnout among the nurses” [E1]." and removed == 0


def test_the_chat_drops_what_the_passage_does_not_talk_about():
    shown, removed = verify_answer(
        "The nurses received higher salaries after the merger [E1].", {"E1": PASSAGE}, 1, judge=NO, quote_instead=True
    )
    assert removed == 1 and "“" not in shown


def test_summaries_are_never_quoted_as_the_papers_own_words():
    shown, removed = verify_answer(
        "Coaching reduced burnout among nurses [S1].", {"S1": PASSAGE}, 1, judge=NO, quote_instead=True
    )
    assert removed == 1 and "“" not in shown


def test_a_line_with_only_a_papers_title_is_kept():
    labels = {"S2": "Attention Is All You Need (2017)\nIt reached 28.4 BLEU.", "E1": PASSAGE}
    answer = "**Paper 2: Attention Is All You Need (2017)**\n- The survey reached 120 nurses [E1]."
    shown, removed = verify_answer(answer, labels, 2, judge=lambda p, s: (0.99, 0.0))
    assert shown == answer and removed == 0
    wrong = answer.replace("2017)**", "2019)**")
    assert "2019" not in verify_answer(wrong, labels, 2, judge=lambda p, s: (0.99, 0.0))[0]


def test_a_title_without_its_not_is_a_finding():
    labels = {"S1": "Aspirin Does Not Reduce Mortality (2020)\nNo effect was seen.", "E1": PASSAGE}
    for line in ("**Aspirin Does Reduce Mortality**", "## Aspirin Does Reduce Mortality", "**Aspirin Does Not Reduce Mortality 99%**"):
        shown, _ = verify_answer(f"{line}\n- The survey reached 120 nurses [E1].", labels, 1, judge=lambda p, s: (0.0, 0.0), quote_instead=True)
        assert line not in shown
