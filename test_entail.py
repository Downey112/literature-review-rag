"""Tests for the statement checker model: the text it is shown (entail.py) and
how grounding.py uses its answers. The model itself is replaced here; how good
it is, is measured in test_benchmark.py."""

from types import SimpleNamespace

import pytest

from entail import Judge, bare_statement, plain_maths, tidy
from grounding import NO_ANSWER, _split_sentences, supported, verify_answer, verify_extraction


def says(follows, contradicts=0.0):
    return lambda premise, statement: (follows, contradicts)


YES, NO = says(0.999), says(0.01)


# --- what the model is shown ------------------------------------------------
@pytest.mark.parametrize(
    "text,shown",
    [
        ("The study found that sleep improved recall.", "Sleep improved recall."),
        ("The authors also point out that little is known about it.", "Little is known about it."),
        ("According to the paper, sleep improved recall.", "Sleep improved recall."),
        ("The study's results showed that sleep improved recall.", "Sleep improved recall."),
        ("However, sleep **improved** recall (p. 4) .", "Sleep improved recall."),
        ("The authors suggest that sleep may improve recall.", "Sleep may improve recall."),
        # nothing to remove, or too little would be left
        ("The study surveyed 120 nurses.", "The study surveyed 120 nurses."),
        ("The study found nothing.", "The study found nothing."),
    ],
)
def test_bare_statement(text, shown):
    assert bare_statement(text) == shown


def test_tidy_closes_the_gap_a_removed_citation_leaves():
    assert tidy("Sleep improved recall  .") == "Sleep improved recall."
    assert tidy("Sleep improved\nrecall") == "Sleep improved recall."


def test_maths_keeps_what_changes_the_meaning():
    assert plain_maths(r"$x \leq y$") != plain_maths(r"$x \geq y$")
    assert plain_maths("$x^{2}$") != plain_maths("$x_{2}$")
    assert "notin" in plain_maths(r"$x \notin A$")


def test_a_text_too_long_to_read_whole_proves_nothing():
    class Tokenizer:
        def encode(self, premise, statement):
            return SimpleNamespace(overflowing=["the rest"])

    assert Judge(session=None, tokenizer=Tokenizer())("A sentence.", "A claim.") == (0.0, 0.0)
    assert Judge(None, None)("word " * 5000, "A claim.") == (0.0, 0.0)


def test_maths_reads_like_the_pdf():
    assert plain_maths(r"a regret bound of $O(\sqrt{T})$ with $\beta_1 = 0.9$") == (
        "a regret bound of O(√T) with β1 = 0.9"
    )


# --- the model decides ------------------------------------------------------
def test_honest_rewording_is_kept_although_few_words_match():
    source = ["Game rewards and absorption enhance the sense of enjoyment."]
    claim = "Rewards and being absorbed in the game make it more fun."
    assert supported(claim, source, judge=YES)
    assert not supported(claim, source)  # the rules alone can't tell


def test_a_word_from_nowhere_is_refused_although_the_rules_see_nothing_wrong():
    source = ["Drought is a major factor limiting soybean production worldwide."]
    claim = "Drought is a major factor limiting maize production worldwide."
    assert supported(claim, source)
    assert not supported(claim, source, judge=NO)


@pytest.mark.parametrize(
    "claim,source",
    [
        ("Sleep improves recall.", "Sleep may improve recall."),
        ("Managers have trained people to use the tool.", "Managers can train people to use the tool."),
        ("Hospitals improved communication.", "Hospitals should improve communication."),
        ("The studies replicated these findings.", "Studies are warranted to replicate these findings."),
        ("Screen time caused poor sleep.", "Screen time was associated with poor sleep."),
        ("The survey reached 1,500 nurses.", "The survey reached 1,200 nurses."),
        ("Treatment reduced symptoms.", "Treatment barely reduced symptoms."),
        ("It was the best method.", "It was an efficient method."),
        ("Clinical trials proved the link.", "Observational studies suggest a link."),
        ("Coping moderated the effect of stress.", "Coping mediated the effect of stress."),
        ("The drug completely reduced pain but did not improve sleep.", "The drug reduced pain but did not improve sleep."),
        ("The drug improves survival and enables recovery.", "The drug may improve survival and recovery."),
        ("Researchers replicated the important trial.", "Researchers should replicate the important trial."),
        ("Deaths fell because of the vaccine rollout.", "Deaths fell since the vaccine rollout."),
    ],
)
def test_a_rule_can_still_say_no_when_the_model_says_yes(claim, source):
    assert not supported(claim, [source], judge=YES)


@pytest.mark.parametrize(
    "claim,source",
    [
        ("Sleep might improve recall.", "Sleep may improve recall."),
        ("The authors recommend better communication.", "Better communication is recommended."),
        ("The goal was to test the tool.", "The study aimed to test the tool."),
        ("Because the groups were alike, the findings can't be generalised.",
         "Given that the groups were alike, it is not possible to generalise the findings."),
        ("As a first step, countries should map hesitancy.",
         "Mapping hesitancy in countries is recommended as an initial step."),
        ("Rates ranged from 27.7% in one country up to 78.1% in another.",
         "Rates ranged from 27.7% in one country to 78.1% in another."),
        ("They recorded 38 visits in total.", "They recorded 38 visits."),
        ("Nobody yet knows how gamification changes buying.", "It is unclear how gamification changes buying."),
        ("How gamification changes buying is still unknown.", "It is unclear how gamification changes buying."),
    ],
)
def test_the_same_caution_in_other_words_is_fine(claim, source):
    assert supported(claim, [source], judge=YES)


def test_a_replaced_word_needs_a_very_sure_model():
    source = ["Leadership was linked to the job satisfaction of nurses."]
    claim = "Leadership was linked to the job performance of nurses."
    assert not supported(claim, source, judge=says(0.97))
    assert supported("Leadership was tied to the job satisfaction of nurses.", source, judge=says(0.99))


def test_swapped_roles_need_a_very_sure_model():
    source = ["Teachers noticed problems more often than student nurses did."]
    claim = "Student nurses noticed problems more often than teachers did."
    assert not supported(claim, source, judge=says(0.97))


def test_the_opposite_can_not_be_hidden_by_a_neighbouring_sentence():
    source = ["The effect of stress on grades is unclear. Many students report stress before exams."]

    def judge(premise, statement):
        return (0.0, 0.99) if premise.endswith("unclear.") else (0.99, 0.0)

    assert not supported("The effect of stress on grades is clear.", source, judge=judge)


def test_rules_only_look_at_the_sentence_the_claim_comes_from():
    # "may" and "20%" belong to another sentence of the passage.
    source = ["Anxiety affected 35% of the nurses. Coaching may help about 20% of them."]
    judge = lambda premise, statement: (0.99 if premise.startswith("Anxiety") else 0.0, 0.0)  # noqa: E731
    assert supported("Anxiety affected 35% of the nurses.", source, judge=judge)


def test_two_papers_in_one_sentence_are_shown_together():
    seen = []

    def judge(premise, statement):
        seen.append(premise)
        return (0.99, 0.0) if "80 nurses" in premise and "90 teachers" in premise else (0.1, 0.0)

    sources = ["The first survey reached 80 nurses.", "The second survey reached 90 teachers."]
    assert supported("The surveys reached 80 nurses and 90 teachers.", sources, judge=judge)
    assert "The first survey reached 80 nurses. The second survey reached 90 teachers." in seen


def test_two_papers_together_must_leave_no_doubt():
    # Joined, the sentences hold every word of the claim, but it mixes them up.
    sources = ["Drug A reduced mortality.", "Drug B reduced blood pressure."]
    judge = lambda premise, statement: (0.95 if "Drug A" in premise and "Drug B" in premise else 0.1, 0.0)  # noqa: E731
    assert not supported("Drug A reduced blood pressure.", sources, judge=judge)


def test_one_paper_can_not_hide_that_the_other_says_the_opposite():
    sources = ["Aspirin reduced mortality in adults.", "Aspirin did not reduce mortality in children."]
    judge = lambda premise, statement: (0.0, 0.99) if premise.startswith("Aspirin did not") else (0.99, 0.0)  # noqa: E731
    assert not supported("Aspirin reduced mortality in children.", sources, judge=judge)


# --- whole sentences only -----------------------------------------------------
def matrix(claim, page, quote, judge):
    raw = {"Results": [{"claim": claim, "quote": quote, "page": 1}]}
    return verify_extraction(raw, [(1, page)], judge=judge)[1]["Results"]


def test_half_a_sentence_proves_nothing():
    page = "The hypothesis that aspirin reduces mortality in older patients remains untested."
    judge = lambda premise, statement: (0.0 if "untested" in premise else 0.99, 0.0)  # noqa: E731
    assert not matrix("Aspirin reduces mortality in older patients.", page, "aspirin reduces mortality in older patients", judge)


def test_the_sentence_before_can_explain_but_not_prove():
    page = "A previous trial found that aspirin reduced mortality. Our trial found no such benefit for the patients."
    judge = lambda premise, statement: (0.99 if "previous" in premise else 0.0, 0.0)  # noqa: E731
    assert not matrix("Aspirin reduced mortality.", page, "Our trial found no such benefit for the patients.", judge)


def test_the_sentence_before_tells_who_it_is():
    page = "We present BERT. It obtains the best results on eleven language tasks."
    judge = lambda premise, statement: (0.99 if "BERT" in premise else 0.4, 0.0)  # noqa: E731
    assert matrix("BERT obtains the best results on eleven language tasks.", page, "It obtains the best results on eleven language tasks.", judge)


def test_species_names_do_not_end_a_sentence():
    assert _split_sentences("Yield rose with B. subtilis and B. pumilus. It fell without.") == [
        "Yield rose with B. subtilis and B. pumilus.",
        "It fell without.",
    ]


# --- through the two functions the app calls ----------------------------------
def test_numbers_may_come_in_another_order_when_the_model_agrees():
    quote = "The prevalence was 9.07% in 2011."
    raw = {"Results": [{"claim": "In 2011, the prevalence was 9.07%.", "quote": quote, "page": 1}]}
    assert not verify_extraction(raw, [(1, quote)], judge=YES)[2]
    assert verify_extraction(raw, [(1, quote)])[2]  # the rules alone play it safe


def test_the_matrix_and_the_chat_both_ask_the_model():
    quote = "Drought is a major factor limiting soybean production worldwide."
    raw = {"Results": [{"claim": quote.replace("soybean", "maize"), "quote": quote, "page": 1}]}
    fields, _, removed = verify_extraction(raw, [(1, quote)], judge=NO)
    assert removed == {"Results": 1} and "maize" not in fields["Results"]
    answer, removed = verify_answer(raw["Results"][0]["claim"][:-1] + " [E1].", {"E1": quote}, 1, judge=NO)
    assert removed == 1 and answer == NO_ANSWER
