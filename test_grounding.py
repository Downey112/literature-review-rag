"""Tests for grounding.py: nothing unproven reaches the matrix or the chat."""

import unittest

import pytest

from grounding import (
    NO_ANSWER,
    NOT_FOUND,
    NOT_STATED,
    NOT_VERIFIED,
    find_quote,
    normalise,
    numbers_in,
    supported,
    verify_answer,
    verify_extraction,
)

QUOTE = "The model was trained using a carefully selected dataset of telecom customers."

PAGE_ONE = (
    "Customer Churn Prediction with Gradient Boosting\n"
    "Ada Smith, Ben Jones\n"
    "Journal of Testing Studies, Vol. 4 No. 2, pp. 11-22, 2024\n"
    "DOI: 10.1234/jts.2024.042\n"
    "Abstract. We study churn."
)
PAGE_TWO = (
    "Method. " + QUOTE + " Results. The proposed model reached an accuracy of "
    "91.66% on the held-out test set. A limitation is that only one telecom "
    "dataset from a single country was used in this work."
)
PAGES = [(1, PAGE_ONE), (2, PAGE_TWO)]


def _claim(claim, quote, page):
    return {"claim": claim, "quote": quote, "page": page}


class NormaliseTests(unittest.TestCase):
    def test_typography(self):
        self.assertEqual(normalise("ﬁne ﬂow predic-\ntion"), "fine flow prediction")
        self.assertEqual(normalise("“A   quote” — next\n"), '"a quote" - next')


class FindQuoteTests(unittest.TestCase):
    def test_hint_page(self):
        self.assertEqual(find_quote(QUOTE, PAGES, 2), 2)

    def test_wrong_hint_finds_real_page(self):
        self.assertEqual(find_quote(QUOTE, PAGES, 1), 2)

    def test_spans_page_break(self):
        left = "end of page one. The model was trained using a carefully"
        right = "selected dataset to evaluate the approach. More text."
        quote = "The model was trained using a carefully selected dataset to evaluate the approach."
        self.assertEqual(find_quote(quote, [(1, left), (2, right)]), 1)

    def test_fuzzy_ocr_typo(self):
        page = "The proposed method significantly improves classiflcation accuracy across all tested datasets here."
        quote = "The proposed method significantly improves classification accuracy across all tested datasets"
        self.assertEqual(find_quote(quote, [(1, page)]), 1)

    def test_short_quote_rejected(self):
        self.assertIsNone(find_quote("only five words right here", [(1, "only five words right here")]))

    def test_invented_quote_rejected(self):
        self.assertIsNone(find_quote(
            "Deep learning outperformed every classical baseline in all twelve countries studied.",
            PAGES,
        ))


class SupportTests(unittest.TestCase):
    def test_numbers_ignore_cites(self):
        self.assertEqual(numbers_in("91.66% (p. 5) [E1] [No. 2, p. 5] 1,234"), {"91.66", "1234"})

    def test_number_not_in_source(self):
        self.assertFalse(supported("Accuracy reached 99% on the test set.", ["Accuracy reached 91.66% on the test set."]))

    def test_low_overlap(self):
        self.assertFalse(supported(
            "Researchers measured patient outcomes in a clinical trial.",
            ["The algorithm uses image pixels to classify satellite photographs."],
        ))

    def test_close_paraphrase(self):
        self.assertTrue(supported(
            "The model improved classification accuracy.",
            ["The model improves classification accuracy on churn."],
        ))

    def test_quoted_phrase_must_exist(self):
        self.assertFalse(supported(
            'The method was "highly reliable" in testing.',
            ["The method was reliable in testing."],
        ))


class VerifyExtractionTests(unittest.TestCase):
    def raw(self, **over):
        raw = {
            "Title": "Customer Churn Prediction with Gradient Boosting",
            "Authors": "Smith, A.; Jones, B.; Ghost, C.",
            "Year": "2024",
            "Journal": "International Journal of Made Up Things",
            "Volume": "4", "Issue": "2", "Pages": "11-22",
            "DOI": "10.1234/jts.2024.042",
            "Methodology": [
                _claim("The model was trained using a carefully selected dataset of telecom customers.", QUOTE, 1),
                _claim("The authors ran a survey of 500 managers.",
                       "We ran a survey of five hundred managers across three continents in 2023.", 2),
            ],
            "Results": [
                _claim("The model reached an accuracy of 99% on the test set.",
                       "The proposed model reached an accuracy of 91.66% on the held-out test set.", 2),
                _claim("The proposed model reached an accuracy of 91.66% on the held-out test set.",
                       "The proposed model reached an accuracy of 91.66% on the held-out test set.", 2),
            ],
            "Limitations": [],
            "Research Gap": "Other industries remain untested.",
        }
        raw.update(over)
        return raw

    def test_claims(self):
        fields, evidence, removed = verify_extraction(self.raw(), PAGES)
        self.assertEqual(
            fields["Methodology"],
            "The model was trained using a carefully selected dataset of telecom customers (p. 2).",
        )
        self.assertEqual(evidence["Methodology"][0]["page"], 2)  # LLM said 1
        self.assertEqual(removed["Methodology"], 1)  # invented survey
        self.assertNotIn("99%", fields["Results"])
        self.assertIn("91.66% on the held-out test set (p. 2).", fields["Results"])
        self.assertEqual(removed["Results"], 1)
        self.assertEqual(fields["Limitations"], NOT_STATED)
        self.assertEqual(fields["Research Gap"], NOT_VERIFIED)  # plain string, no quote
        self.assertEqual(removed["Research Gap"], 1)
        self.assertNotIn("Limitations", removed)

    def test_empty_results(self):
        fields, _, _ = verify_extraction(self.raw(Results=[]), PAGES)
        self.assertEqual(fields["Results"], NOT_FOUND)

    def test_metadata(self):
        fields, _, _ = verify_extraction(self.raw(), PAGES)
        self.assertEqual(fields["Title"], "Customer Churn Prediction with Gradient Boosting")
        self.assertEqual(fields["Authors"], "Smith, A., Jones, B.")  # Ghost dropped
        self.assertEqual(fields["Year"], "2024")
        self.assertEqual(fields["Journal"], "unknown")  # not in the paper
        self.assertEqual((fields["Volume"], fields["Issue"], fields["Pages"]), ("4", "2", "11-22"))
        self.assertEqual(fields["DOI"], "10.1234/jts.2024.042")

    def test_invented_metadata(self):
        fields, _, _ = verify_extraction(
            self.raw(Title="A Totally Different Paper About Weather", Year="2019",
                     Pages="231", DOI="10.9999/fake.1"), PAGES)
        self.assertEqual(fields["Title"], "unknown")
        self.assertEqual(fields["Year"], "unknown")
        self.assertEqual(fields["Pages"], "")
        self.assertEqual(fields["DOI"], "")

    def test_trusted_library_values_win(self):
        fields, _, _ = verify_extraction(self.raw(), PAGES, trusted={"Journal": "Telecom Policy", "Volume": ""})
        self.assertEqual(fields["Journal"], "Telecom Policy")
        self.assertEqual(fields["Volume"], "4")

    def test_not_a_paper(self):
        fields, evidence, removed = verify_extraction({}, [(1, "Invoice 2024 total RM 50")])
        self.assertEqual(fields["Methodology"], NOT_FOUND)
        self.assertEqual(removed, {})
        self.assertEqual(evidence["Results"], [])


class VerifyAnswerTests(unittest.TestCase):
    LABELS = {
        "E1": "The model improves classification accuracy across the tested datasets by 91.66%.",
        "S2": "Methodology: gradient boosting on one telecom dataset. Limitations: one country only.",
    }

    def test_keeps_supported_drops_unsupported(self):
        clean, removed = verify_answer(
            "The model improves classification accuracy across the tested datasets [E1]. "
            "The system cures every disease in every population [E1].",
            self.LABELS, 2)
        self.assertIn("improves classification accuracy", clean)
        self.assertNotIn("cures", clean)
        self.assertEqual(removed, 1)

    def test_unknown_label(self):
        clean, removed = verify_answer(
            "The model improves classification accuracy across the tested datasets [E9].", self.LABELS, 2)
        self.assertEqual((clean, removed), (NO_ANSWER, 1))

    def test_uncited_sentence_dropped(self):
        clean, removed = verify_answer(
            "The model improves classification accuracy across the tested datasets [E1]. "
            "Most researchers agree boosting is the best method overall.", self.LABELS, 2)
        self.assertNotIn("researchers agree", clean)
        self.assertEqual(removed, 1)

    def test_bullets_and_empty_heading(self):
        clean, removed = verify_answer(
            "#### Findings\n"
            "- The model improves classification accuracy across the tested datasets [E1].\n"
            "- The treatment guarantees complete recovery for every patient [E1].\n"
            "#### Other\n"
            "- Unsupported claims should not remain in this section at all [S2].",
            self.LABELS, 2)
        self.assertIn("#### Findings", clean)
        self.assertNotIn("#### Other", clean)
        self.assertNotIn("treatment", clean)
        self.assertEqual(removed, 2)

    def test_short_sentence_kept_and_number_checked(self):
        clean, _ = verify_answer(
            "**Answer:** The model improves classification accuracy across the tested datasets [E1].",
            self.LABELS, 2)
        self.assertIn("**Answer:**", clean)
        clean, removed = verify_answer("Accuracy was 99% [E1].", self.LABELS, 2)
        self.assertEqual((clean, removed), (NO_ANSWER, 1))

    def test_numbers_must_match(self):
        clean, removed = verify_answer(
            "The model improves classification accuracy by 91.66% across tested datasets [E1].", self.LABELS, 2)
        self.assertEqual(removed, 0)
        self.assertIn("91.66%", clean)

    def test_grouped_labels(self):
        clean, removed = verify_answer(
            "Gradient boosting was used on one telecom dataset with improved classification accuracy [E1, S2].",
            self.LABELS, 2)
        self.assertEqual(removed, 0)
        self.assertIn("Gradient boosting", clean)

    def test_table_rows_checked(self):
        clean, removed = verify_answer(
            "| Paper | Finding |\n|---|---|\n"
            "| No. 2 | gradient boosting on one telecom dataset [S2] |\n"
            "| No. 3 | quantum annealing beat everything [S2] |\n\n"
            "The model improves classification accuracy across the tested datasets [E1].",
            self.LABELS, 2)
        self.assertIn("gradient boosting", clean)
        self.assertNotIn("quantum", clean)
        self.assertEqual(removed, 1)


if __name__ == "__main__":
    unittest.main()


class CodexReviewTests(unittest.TestCase):
    """Holes found in review: each must stay closed."""

    def test_dropped_negation(self):
        src = ["The treatment did not significantly reduce mortality in the adult cohort."]
        self.assertFalse(supported("The treatment significantly reduced mortality in the adult cohort.", src))
        self.assertTrue(supported("The treatment did not significantly reduce mortality in adults.", src))

    def test_swapped_numbers_in_extraction(self):
        page = "Group A achieved 80% accuracy and group B achieved 90% accuracy on the test data."
        raw = {"Results": [_claim("Group A achieved 90% accuracy and group B achieved 80% accuracy.", page, 1)]}
        fields, _, removed = verify_extraction(raw, [(1, page)])
        self.assertEqual(removed, {"Results": 1})
        self.assertEqual(fields["Results"], "unknown (the app could not verify this in the paper)")

    def test_fuzzy_quote_cannot_change_a_number(self):
        page = "Overall the proposed model reached an accuracy of 91.66% on the held-out test set."
        quote = "Overall the proposed model reached an accuracy of 99.66% on the held-out test set."
        self.assertIsNone(find_quote(quote, [(1, page)]))

    def test_leading_zero_and_sign(self):
        self.assertEqual(numbers_in("0.8 and .8 and -0.5 and 1,234 and pp. 11-22"), {".8", "-.5", "1234", "11", "22"})
        self.assertTrue(supported("The coefficient was .8 for tenure.", ["The coefficient was 0.8 for tenure."]))

    def test_short_claims_now_checked(self):
        clean, removed = verify_answer(
            "The model improves classification accuracy across the tested datasets [E1]. "
            "The treatment cures cancer.", VerifyAnswerTests.LABELS, 2)
        self.assertNotIn("cures", clean)
        self.assertEqual(removed, 1)

    def test_heading_and_bold_and_maths_numbers(self):
        clean, removed = verify_answer(
            "#### Accuracy was 100%\n**No patients died.**\n$$x = 999$$\n"
            "The model improves classification accuracy across the tested datasets [E1].",
            VerifyAnswerTests.LABELS, 2)
        for bad in ("100%", "patients", "999"):
            self.assertNotIn(bad, clean)
        self.assertEqual(removed, 3)

    def test_llm_written_readable_cite_removed(self):
        clean, _ = verify_answer(
            "The model improves classification accuracy across the tested datasets [E1] [No. 2, p. 999].",
            VerifyAnswerTests.LABELS, 2)
        self.assertNotIn("999", clean)

    def test_label_after_full_stop(self):
        clean, removed = verify_answer(
            "The model improves classification accuracy across the tested datasets. [E1] Gradient boosting was used on one telecom dataset. [S2]",
            VerifyAnswerTests.LABELS, 2)
        self.assertEqual(removed, 0)
        self.assertIn("datasets [E1].", clean)

    def test_latex_not_counted_as_words(self):
        self.assertTrue(supported("The decay rate $\\beta_1 = 0.9$ was used for momentum.", ["Momentum used decay rate β₁ = 0.9."]))

    def test_metadata_tightened(self):
        head = "Ada Smith\nJournal of Testing, Vol. 4, pp. 11-22, 2024\nAbstract. We surveyed 500 managers in this study.\nDOI: 10.1234/example.full"
        refs = "References: Jones (2019) Old work."
        fields, _, _ = verify_extraction(
            {"Authors": "Mallory Smith; Ada Smith", "Year": "2019", "Volume": "500",
             "DOI": "10.1234/example", "Journal": "Journal of Testing"},
            [(1, head), (2, "Body."), (3, refs)])
        self.assertEqual(fields["Authors"], "Ada Smith")
        self.assertEqual(fields["Year"], "unknown")
        self.assertEqual(fields["Volume"], "")
        self.assertEqual(fields["DOI"], "")

    def test_bad_page_hint_and_trusted_scope(self):
        raw = {"Methodology": [_claim("The model was trained using a carefully selected dataset of telecom customers.", QUOTE, float("inf"))]}
        fields, _, _ = verify_extraction(raw, PAGES, trusted={"Results": "made up", "Journal": "Telecom Policy"})
        self.assertIn("(p. 2)", fields["Methodology"])
        self.assertEqual(fields["Results"], NOT_FOUND)
        self.assertEqual(fields["Journal"], "Telecom Policy")


class CitationLineTests(unittest.TestCase):
    def test_real_headers(self):
        ijisae = ("International Journal of Intelligent Systems and Applications in Engineering IJISAE, "
                  "2024, 12(2), 644–653 |  644\nIn a severe business, it is critical to act.")
        fields, _, _ = verify_extraction(
            {"Journal": "International Journal of Intelligent Systems and Applications in Engineering",
             "Volume": "12", "Issue": "2", "Pages": "644–653"}, [(1, ijisae)])
        self.assertEqual((fields["Volume"], fields["Issue"], fields["Pages"]), ("12", "2", "644–653"))
        sonune = "Publication Issue :\nVolume 11, Issue 2\nPage Number :\n28-31\nThe project begins with data."
        fields, _, _ = verify_extraction({"Volume": "11", "Issue": "2", "Pages": "28-31"}, [(1, sonune)])
        self.assertEqual((fields["Volume"], fields["Issue"], fields["Pages"]), ("11", "2", "28-31"))


class LeakFixTests(unittest.TestCase):
    """2026-12-14 audit: each case passed wrongly before its fix."""

    E80_90 = {
        "E1": "Group A achieved 80% accuracy on the first benchmark dataset.",
        "E2": "Group B achieved 90% accuracy on the second benchmark dataset.",
    }
    GOOD = {"E1": "The model improves classification accuracy across the tested datasets by 91.66%."}
    GOOD_LINE = "The model improves classification accuracy across the tested datasets [E1]."

    def test_numbers_not_swapped_between_labels(self):
        clean, removed = verify_answer(
            "Group A achieved 90% accuracy and group B achieved 80% accuracy [E1, E2].", self.E80_90, 2)
        self.assertEqual(clean, NO_ANSWER)
        self.assertEqual(removed, 1)

    def test_numbers_in_cited_label_order_still_kept(self):
        clean, removed = verify_answer(
            "Group A achieved 80% accuracy and group B achieved 90% accuracy [E1, E2].", self.E80_90, 2)
        self.assertEqual(removed, 0)
        self.assertIn("group B achieved 90% accuracy", clean)

    def test_direction_word_flip_rejected(self):
        src = ["The accuracy was higher than expected in the final evaluation."]
        self.assertFalse(supported("The accuracy was lower than expected in the final evaluation.", src))
        self.assertTrue(supported("The accuracy was higher than expected.", src))

    def test_fuzzy_quote_cannot_swap_a_direction_word(self):
        page = ("Overall the proposed model reached an increased accuracy of 91.66% "
                "on the held-out test set across all evaluated customer segments "
                "and geographical regions studied during the trials.")
        self.assertIsNone(find_quote(page.replace("increased", "decreased"), [(1, page)]))

    def test_bold_claim_without_punctuation_is_checked(self):
        clean, removed = verify_answer("**Zero patients died in the trial**:\n" + self.GOOD_LINE, self.GOOD, 1)
        self.assertNotIn("patients", clean)
        self.assertEqual(removed, 1)

    def test_short_fabricated_sentence_dropped(self):
        clean, removed = verify_answer(self.GOOD_LINE + " It was robust.", self.GOOD, 1)
        self.assertNotIn("robust", clean)
        self.assertEqual(removed, 1)

    def test_fabricated_first_table_row_is_checked(self):
        clean, removed = verify_answer(
            "| The papers all cure cancer |\n| " + self.GOOD_LINE[:-1] + " |\n\n" + self.GOOD_LINE, self.GOOD, 1)
        self.assertNotIn("cancer", clean)
        self.assertEqual(removed, 1)

    def test_doi_from_the_reference_list_rejected(self):
        head = "Ada Smith\nJournal of Testing, Vol. 4, 2024\nAbstract. We study churn prediction here."
        refs = "References\nJones (2019). Some other work entirely. https://doi.org/10.9999/other.2019.001"
        fields, _, _ = verify_extraction(
            {"Authors": "Ada Smith", "Year": "2024", "DOI": "10.9999/other.2019.001"},
            [(1, head), (2, "Body text."), (3, refs)])
        self.assertEqual(fields["DOI"], "")


PROBE_E1 = (
    "Dropout decreased test accuracy on CIFAR-10 in our experiments. "
    "The model reached 95.1 percent while the baseline reached 80.2 percent."
)
PROBE_QUOTE = "We found that dropout decreased test accuracy on CIFAR-10 in all of our experiments."
ADAM = "Adam is computationally efficient and has little memory requirements."


class ProbeLeakTests(unittest.TestCase):
    """Round 2 of the 2026-12-14 audit: probes that passed wrongly."""

    def test_number_role_swap_chat(self):
        clean, removed = verify_answer(
            "The model reached 80.2 percent while the baseline reached 95.1 percent [E1].", {"E1": PROBE_E1}, 1)
        self.assertEqual((clean, removed), (NO_ANSWER, 1))

    def test_number_role_swap_matrix(self):
        page = "The proposed model reached 95.1 percent while the baseline reached 80.2 percent on the held-out set."
        raw = {"Results": [_claim(
            "The baseline reached 95.1 percent while the proposed model reached 80.2 percent.", page, 1)]}
        fields, _, removed = verify_extraction(raw, [(1, page)])
        self.assertEqual(removed, {"Results": 1})
        self.assertEqual(fields["Results"], NOT_VERIFIED)

    def test_number_role_kept_when_honest(self):
        clean, removed = verify_answer(
            "The model reached 95.1 percent while the baseline reached 80.2 percent [E1].", {"E1": PROBE_E1}, 1)
        self.assertEqual(removed, 0)
        self.assertIn("95.1 percent", clean)

    def test_added_superlative_chat(self):
        clean, removed = verify_answer(
            "Adam is the most computationally efficient optimizer with little memory requirements [E2].", {"E2": ADAM}, 1)
        self.assertEqual((clean, removed), (NO_ANSWER, 1))

    def test_added_superlative_matrix(self):
        raw = {"Results": [_claim(
            "Dropout was the best regulariser, raising accuracy on CIFAR-10 experiments.", PROBE_QUOTE, 1)]}
        _, _, removed = verify_extraction(raw, [(1, PROBE_QUOTE)])
        self.assertEqual(removed, {"Results": 1})

    def test_source_superlative_kept(self):
        labels = {"E2": "Adam is the best optimizer we tested and has little memory requirements."}
        clean, removed = verify_answer(
            "Adam is the best optimizer we tested with little memory requirements [E2].", labels, 1)
        self.assertEqual(removed, 0)
        self.assertIn("best", clean)

    def test_wrong_subject_name_chat(self):
        clean, removed = verify_answer("Adam decreased test accuracy on CIFAR-10 [E1].", {"E1": PROBE_E1}, 1)
        self.assertEqual((clean, removed), (NO_ANSWER, 1))

    def test_matrix_subject_swap_capitalised(self):
        raw = {"Results": [_claim(
            "Batch normalisation decreased test accuracy on CIFAR-10 in all experiments.", PROBE_QUOTE, 1)]}
        _, _, removed = verify_extraction(raw, [(1, PROBE_QUOTE)])
        self.assertEqual(removed, {"Results": 1})

    def test_matrix_subject_swap_lowercase(self):
        raw = {"Results": [_claim(
            "batch normalisation decreased test accuracy on cifar-10 in all experiments.", PROBE_QUOTE, 1)]}
        _, _, removed = verify_extraction(raw, [(1, PROBE_QUOTE)])
        self.assertEqual(removed, {"Results": 1})

    def test_heading_words_checked(self):
        clean, removed = verify_answer(
            "## Adam outperforms all optimizers\nAdam is computationally efficient [E2].", {"E2": ADAM}, 1)
        self.assertNotIn("outperforms", clean)
        self.assertIn("Adam is computationally efficient", clean)
        self.assertEqual(removed, 1)

    def test_bold_claim_words_checked(self):
        labels = {"E1": "Dropout decreased test accuracy on CIFAR-10 in our experiments."}
        clean, removed = verify_answer(
            "**Dropout harms accuracy**\nDropout decreased test accuracy on CIFAR-10 [E1].", labels, 1)
        self.assertNotIn("harms", clean)
        self.assertIn("Dropout decreased test accuracy", clean)

    def test_true_sentences_with_word_forms_kept(self):
        labels = {"E1": "Our models require significantly less time to train. "
                        "It takes less than a day to learn high quality word vectors from a 1.6 billion words data set."}
        clean, removed = verify_answer(
            "Training the models required significantly less time [E1]. "
            "Learning high quality word vectors from a 1.6 billion words data set takes less than a day [E1].",
            labels, 1)
        self.assertEqual(removed, 0)


class CodexRound3Tests(unittest.TestCase):
    """Codex review of the 2026-12-14 fixes: leaks and false drops."""

    def _kept(self, claim, quote, page):
        _, evidence, _ = verify_extraction({"Results": [_claim(claim, quote, 1)]}, [(1, page)])
        return bool(evidence["Results"])

    def _dropped(self, answer, labels):
        return verify_answer(answer, labels, len(labels))[1] > 0

    def test_quote_cut_from_negated_sentence(self):
        q = "Dropout improved accuracy across all validation folds."
        self.assertFalse(self._kept(q, q, "The authors did not find that dropout improved accuracy across all validation folds."))

    def test_fuzzy_quote_cannot_drop_a_negating_prefix(self):
        page = "The intervention was ineffective at reducing hospital admissions during the twelve week follow-up period."
        fake = page.replace("ineffective", "effective")
        self.assertFalse(self._kept(fake, fake, page))

    def test_direction_judged_per_clause(self):
        q = "Dropout decreased accuracy, while augmentation increased recall."
        self.assertFalse(self._kept("Dropout increased accuracy.", q, q))

    def test_acronym_results_swapped_between_papers(self):
        self.assertTrue(self._dropped(
            "CNN achieved 90% accuracy, while SVM achieved 80% accuracy [E1, E2].",
            {"E1": "The SVM achieved 90% accuracy.", "E2": "The CNN achieved 80% accuracy."}))

    def test_signed_and_grouped_numbers(self):
        self.assertTrue(self._dropped(
            "The treatment yielded −5 mV, and the control yielded −2 mV [E1].",
            {"E1": "The treatment yielded −2 mV, and the control yielded −5 mV."}))
        self.assertTrue(self._dropped(
            "The concentration reached 1,234.5 mg/L [E1].", {"E1": "The concentration reached 1,234.1 mg/L."}))

    def test_claims_hidden_in_formatting(self):
        labels = {"E1": "The model used dropout."}
        line = "The model used dropout [E1]."
        for fake, word in (("## Dropout failed", "failed"),
                           ("| Dropout eliminated all errors |\n| --- |", "eliminated"),
                           ("Dropout eliminated every error. $$x=x$$", "every")):
            self.assertNotIn(word, verify_answer(fake + "\n" + line, labels, 1)[0])

    def test_short_words_and_acronyms_checked(self):
        labels = {"E1": "The model improved accuracy."}
        self.assertTrue(self._dropped("SVM improved accuracy [E1].", labels))
        self.assertNotIn("fly", verify_answer("The model improved accuracy [E1].\nIt can fly.", labels, 1)[0])

    def test_doi_needs_a_left_boundary(self):
        fields, _, _ = verify_extraction({"DOI": "10.1234/test"}, [(1, "Paper\ndoi 110.1234/test")])
        self.assertEqual(fields["DOI"], "")

    def test_true_sentences_kept(self):
        self.assertFalse(self._dropped("The treatment reduced mortality [E1].",
                                       {"E1": "The treatment reduced mortality but did not change readmissions."}))
        self.assertTrue(supported("The classifier reached 90% accuracy.",
                                  ["The classifier reached an overall accuracy of 90%. The baseline classifier reached 80% accuracy."]))
        self.assertTrue(supported("İzmir provided the validation dataset.", ["İzmir provided the validation dataset."]))
        self.assertTrue(supported("The results were significantly better [E1].",
                                  ["The results were better, a difference of high significance."]))


# --- hedging and causal-language probes ---------------------------------

import pytest as _pytest


@_pytest.mark.parametrize("statement,source", [
    ("Exercise lowers blood pressure in adults.", "Exercise may lower blood pressure in adults."),
    ("The drug cures the disease in patients.", "The drug might cure the disease in patients."),
    ("The model improves accuracy on the dataset.", "The model sometimes improves accuracy on the dataset."),
    ("Exercise causes lower blood pressure in adults.", "Exercise was associated with lower blood pressure in adults."),
    ("Smoking led to lung cancer among the participants.", "Smoking was correlated with lung cancer among the participants."),
    ("Stress results in poor sleep in students.", "Stress is linked to poor sleep in students."),
])
def test_hedge_removed_or_causal_upgrade_is_rejected(statement, source):
    assert not supported(statement, [source])


@_pytest.mark.parametrize("statement,source", [
    ("Exercise may lower blood pressure in adults.", "Exercise may lower blood pressure in adults."),
    ("Exercise might lower blood pressure in adults.", "Exercise may lower blood pressure in adults."),
    ("Exercise was associated with lower blood pressure in adults.", "Exercise was associated with lower blood pressure in adults."),
    ("Smoking caused lung cancer among the participants.", "Smoking caused lung cancer among the participants."),
])
def test_faithful_hedging_and_causality_still_pass(statement, source):
    assert supported(statement, [source])


def test_negating_prefix_flip_is_rejected():
    from grounding import supported
    assert not supported("The intervention was unsuccessful in improving scores.",
                         ["The intervention was successful in improving scores."])
    assert not supported("The intervention was successful in improving scores.",
                         ["The intervention was unsuccessful in improving scores."])


def test_more_fewer_flip_is_rejected():
    from grounding import supported
    assert not supported("Dropout was fewer than 10 participants.",
                         ["Dropout was more than 10 participants."])
    assert not supported("Dropout was more than 10 participants.",
                         ["Dropout was fewer than 10 participants."])


def test_honest_paraphrases_still_pass_polarity():
    from grounding import supported
    assert supported("The intervention was successful in improving scores.",
                     ["The intervention was successful in improving scores."])
    assert supported("Dropout was more than 10 participants.",
                     ["Dropout was more than 10 participants overall."])


def test_near_negators_do_not_flip_into_plain_claims():
    from grounding import supported
    leaks = [
        ("The treatment is effective.", "The treatment was rarely effective."),
        ("Treatment reduced symptoms.", "Treatment barely reduced symptoms."),
        ("The drug works.", "The drug seldom works."),
        ("The effect was large.", "The effect was unlikely to be large."),
        ("The drug works.", "Whether the drug works remains unclear."),
        ("The treatment works well.", "The treatment hardly works well."),
    ]
    for claim, source in leaks:
        assert not supported(claim, [source]), (claim, source)
    # honest restatements that keep the near-negator still pass
    assert supported("The treatment was rarely effective.", ["The treatment was rarely effective."])


def test_opposite_group_word_is_not_supported_by_the_other_group():
    # "women" must not ride on a source that only says "men"
    assert not supported("Participants were mostly women.", ["Participants were mostly men."])
    assert not supported("The scheme helped adults.", ["The scheme helped children."])
    assert not supported("Scores were measured after training.", ["Scores were measured before training."])


def test_opposite_group_words_still_allow_honest_sentences():
    assert supported("Participants were mostly men.", ["Participants were mostly men."])
    assert supported(
        "The scheme helped women.", ["The scheme helped men and women."])
    assert supported("The scheme helped girls.", ["The scheme helped female pupils and girls."])


def test_causal_verbs_prevents_cures_not_from_correlation():
    assert not supported("Smoking prevents lung disease.", ["Smoking was linked to lung disease."])
    assert not supported("The drug cures the infection.", ["The drug was associated with the infection."])


def test_percent_and_money_units_must_match_source():
    assert not supported("Revenue grew 5%.", ["Revenue grew 5 million."])
    assert not supported("The cost was $5 million.", ["The cost was 5 million yen."])
    assert supported("Accuracy was 90%.", ["Accuracy was 90 percent."])
    assert supported("The cost was $5 million.", ["The cost was $5 million."])
    assert supported("Accuracy of 90%, n = 90.", ["Accuracy was 90%. We tested n = 90 samples."])


def test_unit_word_swap_is_not_supported():
    from grounding import supported
    assert not supported("Training takes 3 hours on GPUs.", ["Training takes 3 days on GPUs."])
    assert not supported("The dose was 5 mg.", ["The dose was 5 kg."])
    assert supported("Training takes 3 days on GPUs.", ["Training takes 3 days on GPUs."])
    assert supported("Training took 3 day.", ["Training took 3 day."])


def test_causal_word_not_added_to_plain_source():
    from grounding import supported as _sup
    src = "Students who slept less scored lower on the exam."
    assert not _sup("Students who slept less scored lower because of sleep loss.", [src])
    assert not _sup("Sleeping less caused lower exam scores.", [src])
    assert _sup("Sleep loss caused lower exam scores.",
                ["Sleep loss caused lower exam scores in the sample."])


# --- swapped quantifier / arm / metric probes (auto run) ---
import pytest as _pytest


@_pytest.mark.parametrize("statement, source", [
    ("Few participants improved after treatment.", "Most participants improved after treatment."),
    ("The model reached 95% recall on the test set.", "The model reached 95% precision on the test set."),
    ("Participants who received the placebo improved.", "Participants who received the drug improved."),
])
def test_swapped_quantifier_arm_or_metric_is_not_supported(statement, source):
    assert not supported(statement, [source])


@_pytest.mark.parametrize("statement, source", [
    ("Most participants improved after treatment.", "Most participants improved after treatment."),
    ("The model reached 95% recall on the test set.", "The model reached 95% recall and 90% precision on the test set."),
    ("Participants who received the placebo improved.", "Participants who received the placebo or the drug improved."),
])
def test_honest_quantifier_arm_or_metric_still_supported(statement, source):
    assert supported(statement, [source])


class SwapAndNegatedSignificanceTests(unittest.TestCase):
    LEAKS = [
        ("The treatment significantly reduced pain.",
         "The treatment reduced pain, but the difference was not significant."),
        ("Drug A is more effective than drug B.", "Drug B is more effective than drug A."),
        ("BERT outperformed GPT.", "GPT outperformed BERT."),
        ("Loss decreased by 5 points.", "Loss increased by 5 points."),
    ]
    HONEST = [
        ("BERT outperformed GPT.", "In our tests BERT outperformed GPT."),
        ("Drug A is more effective than drug B.", "Drug A is more effective than drug B."),
        ("Loss decreased by 5 points.", "Loss decreased by 5 points after training."),
        ("The treatment significantly reduced pain.",
         "The treatment significantly reduced pain."),
    ]

    def test_leaks_rejected(self):
        for statement, source in self.LEAKS:
            self.assertFalse(supported(statement, [source]), statement)

    def test_honest_kept(self):
        for statement, source in self.HONEST:
            self.assertTrue(supported(statement, [source]), statement)


def test_unit_word_cannot_ride_on_percentage():
    # "30 mg" is not "30%": the source only gives the number as a percentage.
    assert not supported("Mortality fell by 30 mg.", ["Mortality fell by 30%."])
    assert supported("Mortality fell by 30%.", ["Mortality fell by 30%."])
    assert supported("Mortality fell by 30 mg.", ["Mortality fell by 30 mg."])


# --- number-bound split labels and direction (auto probe round) -----------

@pytest.mark.parametrize("claim,source", [
    ("The model achieved 92% accuracy on the test set.",
     "The model achieved 92% accuracy on the training set and 80% on the test set."),
    ("Accuracy improved by 5% and recall dropped.",
     "Accuracy dropped by 5% and recall improved."),
    ("The study found a 30% increase in sales.",
     "The study found a 30% decrease in costs and an increase in sales."),
])
def test_number_label_and_direction_swaps_are_rejected(claim, source):
    assert not supported(claim, [source])


@pytest.mark.parametrize("claim,source", [
    ("The model achieved 92% on the training set.",
     "The model achieved 92% on the training set and 80% on the test set."),
    ("Accuracy dropped by 5%.", "Accuracy dropped by 5% and recall improved."),
    ("Sales increased by 30%.", "Sales increased by 30%."),
])
def test_honest_number_label_and_direction_still_supported(claim, source):
    assert supported(claim, [source])


def test_above_below_and_time_units_are_not_interchangeable():
    # Found by adversarial probes: these used to be accepted.
    assert not supported("The error rate is below 5%.", ["The error rate is above 5%."])
    assert not supported("The effect lasted a year.", ["The effect lasted a week."])
    assert not supported("Follow-up was 6 months.", ["Follow-up was 6 weeks."])
    assert supported("The error rate is below 5%.", ["The error rate is below 5%."])
    assert supported("The effect lasted a year.", ["The effect lasted a year."])


@pytest.mark.parametrize("claim,source", [
    ("The model achieved 92% accuracy.", "The model achieved 92% recall."),
    ("Results prove the hypothesis.", "Results are consistent with the hypothesis."),
    ("The drug eliminates symptoms.", "The drug reduces symptoms."),
])
def test_metric_swap_and_certainty_verbs_are_rejected(claim, source):
    from grounding import supported
    assert not supported(claim, [source])


@pytest.mark.parametrize("claim,source", [
    ("The model achieved 92% accuracy.", "The model achieved 92% accuracy on the test set."),
    ("The model reached 92% sensitivity.", "The model reached 92% recall."),
    ("The drug eliminates symptoms.", "The drug eliminates symptoms in most patients."),
])
def test_honest_metric_and_certainty_claims_still_supported(claim, source):
    from grounding import supported
    assert supported(claim, [source])


@pytest.mark.parametrize("claim,source", [
    ("Trained on 1 million images.", "Trained on 1 billion images."),
    ("The algorithm runs in linear time.", "The algorithm runs in quadratic time."),
    ("The effect persisted after 12 months.", "The effect disappeared after 12 months."),
    ("Performance was better than human experts.", "Performance was comparable to human experts."),
    ("The new method was superior to the baseline.", "The new method was equivalent to the baseline."),
    ("Participants were randomly assigned to groups.", "Participants were assigned to groups by convenience."),
    ("Dropout was higher in the control group.", "Dropout was higher in the treatment group."),
    ("Sleep deprivation impairs memory in rats.", "Sleep deprivation impairs memory in humans."),
    ("Researchers discovered that X causes Y.", "Researchers hypothesised that X causes Y."),
])
def test_scale_scope_and_status_swaps_are_rejected(claim, source):
    from grounding import supported
    assert not supported(claim, [source])


@pytest.mark.parametrize("claim,source", [
    ("Trained on 1 million images.", "Trained on 1 million images."),
    ("The algorithm runs in linear time.", "The algorithm runs in linear time in practice."),
    ("The effect persisted after 12 months.", "The effect persisted after 12 months."),
    ("Dropout was higher in the control group.", "Dropout was higher in the control group."),
])
def test_honest_scale_and_scope_claims_still_supported(claim, source):
    from grounding import supported
    assert supported(claim, [source])


def test_number_cannot_move_to_a_different_measure():
    src = "The drug reduced hospital stays by 20%."
    assert not supported("The drug reduced mortality by 20%.", [src])
    assert supported("The drug reduced hospital stays by 20%.", [src])
    assert supported(
        "The drug reduced mortality by 20%.",
        ["The drug reduced mortality by 20% and hospital stays by 10%."],
    )


def test_points_cannot_ride_on_percent():
    assert not supported("Accuracy improved by 5 points.", ["Accuracy improved by 5 percent."])
    assert not supported("Accuracy rose 5 percentage points.", ["Accuracy rose 5%."])
    assert supported("Accuracy rose 5 percentage points.", ["Accuracy rose 5 percentage points."])
    assert supported("Accuracy improved by 5 points.", ["Accuracy improved by 5 points (80% to 85%)."])


class NextNounBindingTests(unittest.TestCase):
    def test_count_not_moved_to_subgroup_label(self):
        src = ["The sample comprised 120 participants, 60 women."]
        self.assertFalse(supported("The sample comprised 120 women.", src))
        self.assertFalse(supported("There were 120 women.", ["There were 120 participants and 60 women."]))

    def test_honest_counts_kept(self):
        src = ["The sample comprised 120 participants, 60 women."]
        self.assertTrue(supported("The sample comprised 120 participants.", src))


def test_well_vs_poorly_tolerated_and_necessary_vs_sufficient_rejected():
    from grounding import supported
    assert not supported("The drug was well tolerated.", ["The drug was poorly tolerated."])
    assert not supported("Attention is necessary for the task.", ["Attention is sufficient for the task."])
    assert supported("The drug was poorly tolerated.", ["The drug was poorly tolerated."])


def test_dropping_only_condition_rejected():
    from grounding import supported
    src = ["Performance improved only when the dataset was large."]
    assert not supported("Performance improved when the dataset was large.", src)
    assert supported("Performance improved only when the dataset was large.", src)


def test_direction_flip_hidden_by_shared_direction_word():
    # "larger" is shared, but improves vs degrades is a flip.
    assert not supported("The model improves with larger data.",
                         ["The model degrades with larger data."])
    assert not supported("The model degrades with larger data.",
                         ["The model improves with larger data."])
    assert supported("The model improves with larger data.",
                     ["The model improves with larger data."])
    assert supported("Accuracy improves with larger data.",
                     ["Accuracy increased with larger data."])


class TestRoleSwapAndRobustness:
    def test_cause_and_effect_swapped_is_rejected(self):
        src = "Unemployment is expected to decrease inflation."
        assert not supported("Inflation is expected to decrease unemployment.", [src])

    def test_same_direction_still_supported(self):
        src = "Unemployment is expected to decrease inflation."
        assert supported("Unemployment is expected to decrease inflation.", [src])

    def test_passive_and_with_paraphrases_kept(self):
        assert supported("Exercise reduces depression.", ["Depression is reduced by exercise."])
        assert supported("Sleep improves memory.", ["Memory improves with sleep."])

    def test_robust_vs_sensitive_rejected(self):
        assert not supported("The model is robust to noise.", ["The model is sensitive to noise."])


def test_to_vs_by_number_not_swapped():
    from grounding import supported
    assert not supported("Cost fell to 5 dollars.", ["Cost fell by 5 dollars."])
    assert not supported("Cost fell by 5 dollars.", ["Cost fell to 5 dollars."])
    assert supported("Cost fell by 5 dollars.", ["Cost fell by 5 dollars in 2020."])
    assert supported("Accuracy rose from 80% to 90%.", ["Accuracy rose from 80% to 90%."])


def test_under_vs_over_threshold_is_not_supported():
    # "under 18" must not ride on a source that excluded patients "over 18".
    assert not supported("Patients under 18 were excluded.", ["Patients over 18 were excluded."])
    assert not supported("Participants over 65 were enrolled.", ["Participants under 65 were enrolled."])
    assert supported("Patients under 18 were excluded.", ["Patients under 18 were excluded."])


def test_place_not_credited_with_direction_of_other_place():
    src = ["Revenue grew 10% in Asia and fell in Europe."]
    assert not supported("Revenue grew 10% in Europe.", src)
    assert not supported("Revenue grew in Europe.", src)
    assert supported("Revenue grew 10% in Asia.", src)
    assert supported("Revenue fell in Europe.", src)


def test_group_not_credited_with_direction_of_other_group():
    src = ["Anxiety decreased in the control group and increased in the intervention group."]
    assert not supported("Anxiety decreased in the intervention group.", src)
    assert supported("Anxiety decreased in the control group.", src)


def test_elided_clause_does_not_drop_honest_multi_effect_sentence():
    src = ["The drug improved survival and reduced pain in patients."]
    assert supported("The drug improved survival in patients.", src)


@pytest.mark.parametrize("statement,source", [
    ("The treatment was effective in the long term.", "The treatment was effective in the short term."),
    ("The study found a strong correlation.", "The study found a weak correlation."),
    ("The error rate was halved.", "The error rate was doubled."),
    ("The effect was observed in both groups.", "The effect was observed in the treatment group only."),
    ("The approach is faster.", "The approach is slower."),
])
def test_opposite_word_swaps_are_not_supported(statement, source):
    assert not supported(statement, [source])


@pytest.mark.parametrize("statement,source", [
    ("The treatment was effective in the long term.", "The treatment was effective in the long term."),
    ("The study found a strong correlation.", "The study found a strong correlation between age and income."),
    ("The error rate was halved.", "The error rate was halved after retraining."),
])
def test_matching_words_still_supported(statement, source):
    assert supported(statement, [source])


def test_number_bounds_cannot_be_dropped_or_flipped():
    from grounding import supported
    leaks = [
        ("Participants numbered 40.", "Participants numbered at most 40."),
        ("Participants numbered 40.", "Participants numbered at least 40."),
        ("Over 40 participants joined.", "Fewer than 40 participants joined."),
        ("Costs were 5 dollars.", "Costs were up to 5 dollars."),
    ]
    for statement, source in leaks:
        assert not supported(statement, [source]), statement


def test_number_bounds_kept_are_accepted():
    from grounding import supported
    assert supported("There were at least 40 participants.", ["There were at least 40 participants."])
    assert supported("More than 40 people took part.", ["Over 40 people took part."])
    assert supported("There were 40 participants.", ["There were 40 participants in total."])


def test_cross_label_comparison_must_match_counts():
    from grounding import verify_answer, NO_ANSWER
    labels = {
        "E1": "Paper A enrolled 80 patients and reported a 12% reduction in mortality.",
        "E2": "Paper B enrolled 90 patients and reported no change in mortality.",
    }
    wrong, _ = verify_answer("Paper A enrolled more patients than Paper B [E1, E2].", labels, 2)
    assert wrong == NO_ANSWER
    right, _ = verify_answer("Paper A enrolled fewer patients than Paper B [E1, E2].", labels, 2)
    assert right != NO_ANSWER


def test_causal_role_swap_with_lead_to_and_passive_is_rejected():
    from grounding import supported
    for s, src in [
        ("Stress leads to insomnia.", "Insomnia leads to stress."),
        ("Inflation results in unemployment.", "Unemployment results in inflation."),
        ("Obesity is caused by inactivity.", "Inactivity is caused by obesity."),
        ("Smoking contributed to cancer.", "Cancer contributed to smoking."),
    ]:
        assert not supported(s, [src]), s


def test_causal_honest_paraphrases_still_pass():
    from grounding import supported
    assert supported("Stress leads to insomnia.", ["Stress leads to insomnia in adults."])
    assert supported("Inactivity causes obesity.", ["Obesity is caused by inactivity."])
    assert supported("Obesity is caused by inactivity.", ["Inactivity causes obesity."])


def test_unaffected_must_not_ride_on_sensitive():
    assert not supported("The method is unaffected by noise.", ["The method is sensitive to noise."])
    assert not supported("The method is sensitive to noise.", ["The method is unaffected by noise."])
    assert not supported("The model is invariant to rotation.", ["The model is fragile under rotation."])


def test_unaffected_honest_paraphrase_passes():
    assert supported("The method is unaffected by noise.", ["The method is unaffected by noise levels."])


def test_swapped_roles_for_impair_style_verbs_are_rejected():
    from grounding import supported
    assert not supported("Sleep deprivation impairs memory.", ["Memory impairs sleep deprivation."])
    assert not supported("Exercise prevents depression.", ["Depression prevents exercise."])
    assert not supported("Stress weakens immunity.", ["Immunity weakens stress."])
    assert supported("Sleep deprivation impairs memory.", ["Sleep deprivation impairs memory."])


def test_absolute_intensifiers_cannot_replace_softer_words():
    from grounding import supported
    assert not supported("Prior work has completely ignored rural populations.",
                         ["Prior work has largely ignored rural populations."])
    assert not supported("The drug fully eliminates symptoms.", ["The drug reduces symptoms."])
    assert not supported("Results were entirely consistent across sites.",
                         ["Results were mostly consistent across sites."])
    assert not supported("The effect is exclusively found in adults.",
                         ["The effect is found in adults."])
    assert supported("Prior work has completely ignored rural populations.",
                     ["Prior work has completely ignored rural populations."])


def test_compared_against_side_cannot_become_the_subject():
    src = "Patients in the treatment group had higher scores than the control group."
    assert not supported("Patients in the control group had higher scores.", [src])
    assert supported("Patients in the treatment group had higher scores.", [src])


def test_spelled_number_must_match_source():
    src = "Results were replicated in two countries."
    assert not supported("Results were replicated in three countries.", [src])
    assert supported("Results were replicated in two countries.", [src])
    assert supported("Results were replicated in three countries.", ["Results were replicated in three countries."])


def test_against_qualifier_cannot_be_swapped():
    src = "The vaccine is 90% effective against mild disease."
    assert not supported("The vaccine is 90% effective against severe disease.", [src])
    assert supported("The vaccine is 90% effective against mild disease.", [src])


def test_head_count_cannot_ride_on_data_items():
    src = "The model was evaluated on 500 images."
    assert not supported("The model was evaluated on 500 participants.", [src])
    assert not supported("The study enrolled 500 patients.", ["The study enrolled 500 questions."])


def test_head_count_still_matches_people():
    assert supported("The study enrolled 500 participants.", ["The study enrolled 500 participants."])


def test_symbolic_inequality_flip_is_rejected():
    assert not supported("p < 0.05 for the main effect.", ["p > 0.05 for the main effect."])
    assert not supported("Accuracy was > 90%.", ["Accuracy was < 90%."])
    assert not supported("Error was ≥ 5 points.", ["Error was ≤ 5 points."])


def test_symbolic_inequality_honest_paraphrase_is_kept():
    assert supported("The main effect had p < 0.05.", ["The main effect had p < 0.05."])
    assert supported("Accuracy was > 90%.", ["Accuracy was > 90%."])


def test_counted_thing_cannot_be_swapped_for_another():
    assert not supported("The model was trained on 1M images.", ["The model was trained on 1M tokens."])
    assert not supported("The model used 5 layers.", ["The model used 5 epochs."])
    assert supported("The model was trained on 1M images.", ["The model was trained on 1M images."])


@pytest.mark.parametrize("claim,source", [
    ("Accuracy rose to 85% in 2019.", "Accuracy rose to 85% in 2021; in 2019 it was 70%."),
    ("Accuracy was 85% in 2019 and 70% in 2021.", "Accuracy was 85% in 2021 and 70% in 2019."),
    ("Group A scored 80 and group B scored 60.", "Group A scored 60 and group B scored 80."),
    ("Group A scored 80.", "Group B scored 80, whereas group A scored 60."),
])
def test_swapped_label_or_year_numbers_rejected(claim, source):
    assert not supported(claim, [source])


@pytest.mark.parametrize("claim,source", [
    ("In 2019 accuracy was 85%.", "Accuracy was 85% in 2019 and 70% in 2021."),
    ("Group B scored 60.", "Group A scored 80 and group B scored 60."),
    ("Accuracy rose to 70% in 2021.", "Accuracy rose to 70% in 2021."),
])
def test_correct_label_or_year_pairs_kept(claim, source):
    assert supported(claim, [source])


class TestRatePeriod:
    def test_annual_rate_not_total(self):
        from grounding import supported
        assert not supported("Revenue grew 8% annually.", ["Revenue grew 8% in total over the decade."])
        assert not supported("Sales rose 5% per month.", ["Sales rose 5% per year."])
        assert not supported("Costs rose 3% in total.", ["Costs rose 3% annually."])

    def test_honest_period_paraphrase_kept(self):
        from grounding import supported
        assert supported("Revenue grew 8% annually.", ["Revenue grew 8% per year."])
        assert supported("Revenue grew 8% each year.", ["Revenue grew 8% yearly."])


def test_design_claims_need_source_wording():
    # "randomly" / "blinded" are study-design claims the source must make
    assert not supported("Participants were randomly assigned to groups.",
                         ["Participants were assigned to groups by their teachers."])
    assert not supported("The trial was double-blinded and enrolled 40 adults.",
                         ["The trial enrolled 40 adults."])
    assert supported("Participants were randomly assigned to groups.",
                     ["Participants were randomly assigned to two groups."])
    assert supported("Participants were assigned to groups at random.",
                     ["Participants were randomly assigned to groups."])


def test_firms_not_households_and_claim_not_deny():
    from grounding import supported
    assert not supported("The survey covered 2,000 firms.",
                         ["The survey covered 2,000 households."])
    assert not supported("The authors claim the method is faster.",
                         ["The authors deny the method is faster."])
    assert supported("The survey covered 2,000 firms.",
                     ["The survey covered 2,000 firms."])
    assert supported("The authors claim the method is faster.",
                     ["The authors claim the method is faster."])


def test_fraction_word_must_match_source():
    from grounding import supported
    assert not supported("Treatment reduced pain by half.", ["Treatment reduced pain by a third."])
    assert supported("Treatment reduced pain by half.", ["Treatment reduced pain by half."])
    assert supported("Treatment reduced pain by half.", ["Treatment reduced pain by 50%."])


def test_hedge_in_neighbouring_clause_is_not_dropped():
    from grounding import supported
    src = ["Weight loss was observed in participants; the intervention may have contributed."]
    assert not supported("The intervention led to weight loss.", src)
    assert supported("Weight loss was observed in participants.", src)


def test_rate_kind_cannot_be_swapped():
    from grounding import supported
    assert not supported("The error rate was 5 percent.", ["The dropout rate was 5 percent."])
    assert not supported("The 5% error rate was reported.", ["A 5% dropout rate was reported."])
    assert supported("The dropout rate was 5 percent.", ["The dropout rate was 5 percent."])
    assert supported("The error rate was 5 percent.", ["The error rate was 5 percent in 2020."])


def test_multiplier_claim_needs_multiplier_in_source():
    from grounding import supported
    assert not supported("Costs were 3 times higher.", ["Costs were 3 percent higher."])
    assert not supported("Costs rose 2x.", ["Costs rose 2%."])
    assert supported("Costs were 3 times higher.", ["Costs were 3 times higher in 2020."])


def test_dropping_a_frequency_hedge_is_not_supported():
    # "generally safe in most cases" must not become a flat "is safe".
    src = "The drug is generally safe in most cases but caused severe nausea."
    assert not supported("The drug is safe.", [src])
    assert supported("The drug is generally safe.", [src])
    assert not supported("Patients usually recover.", ["Patients rarely recover."]) 


def test_doubled_not_supported_by_plain_increase():
    assert not supported("Sales doubled after the campaign.", ["Sales increased after the campaign."])
    assert not supported("The cost was halved after the change.", ["The cost fell after the change."])


def test_doubled_supported_when_source_says_so():
    assert supported("Sales doubled after the campaign.", ["Sales doubled after the campaign."])
    assert supported("Sales doubled after the campaign.", ["Sales rose twofold after the campaign."])
    assert supported("Sales doubled after the campaign.", ["Sales rose by 100% after the campaign."])


def test_quantity_word_does_not_replace_a_removed_hedge():
    src = "Treatment may reduce pain in some patients."
    assert not supported("Treatment reduces pain in some patients.", [src])
    assert supported("Treatment may reduce pain in some patients.", [src])
    assert supported("Treatment might lower pain in some patients.", [src])


def test_imperial_unit_cannot_ride_on_metric():
    assert not supported("Treatment led to weight loss of 5 kg.",
                         ["Treatment led to weight loss of 5 lb."])
    assert supported("Treatment led to weight loss of 5 kilograms.",
                     ["Treatment led to weight loss of 5 kg."])


def test_due_to_needs_causal_source():
    assert not supported("Revenue grew 12% due to the campaign.",
                         ["Revenue grew 12% and the campaign ran during the same period."])
    assert supported("Revenue grew 12% due to the campaign.",
                     ["Revenue grew 12% due to the campaign."])


_SCREEN = ["Higher screen time was associated with lower sleep quality in 412 adolescents (r = -0.31)."]


def test_direction_word_must_stay_on_its_own_noun():
    from grounding import supported
    assert not supported("Screen time was associated with higher sleep quality in 412 adolescents.", _SCREEN)
    assert not supported("Lower screen time was associated with lower sleep quality in 412 adolescents.", _SCREEN)
    assert not supported("Higher screen time was associated with higher sleep quality.", _SCREEN)


def test_direction_word_honest_paraphrases_still_pass():
    from grounding import supported
    assert supported("Higher screen time was associated with lower sleep quality in 412 adolescents.", _SCREEN)
    assert supported("Lower sleep quality was associated with higher screen time in 412 adolescents.", _SCREEN)


def test_conclude_not_upgraded_from_question_and_proposed_not_baseline():
    from grounding import supported
    assert not supported("The authors conclude the intervention is effective.",
                         ["The authors question whether the intervention is effective."])
    assert not supported("Accuracy was 80% for the proposed method.",
                         ["Accuracy was 80% for the baseline method."])
    assert not supported("The result held in both groups.",
                         ["The result held in one group but not the other."])


def test_conclude_proposed_both_honest_cases_still_pass():
    from grounding import supported
    assert supported("The authors conclude the intervention is effective.",
                     ["The authors conclude that the intervention is effective."])
    assert supported("Accuracy was 80% for the proposed method.",
                     ["Accuracy was 80% for the proposed method and 70% for the baseline."])
    assert supported("The result held in both groups.",
                     ["The result held in both groups."])


# Intended / proposed actions must not become completed facts.
import pytest as _pytest_intent


@_pytest_intent.mark.parametrize("statement,source", [
    ("The tax was removed.", "The tax was proposed to be removed."),
    ("The company launched the product.", "The company plans to launch the product."),
    ("The team built the system.", "The team intends to build the system."),
    ("Policy reduced emissions.", "Policy is intended to reduce emissions."),
    ("The method was adopted.", "The method was recommended to be adopted."),
    ("The fund was cut.", "The fund is scheduled to be cut."),
])
def test_intended_action_is_not_a_completed_fact(statement, source):
    from grounding import supported
    assert not supported(statement, [source])


def test_intended_action_kept_when_statement_keeps_the_hedge():
    from grounding import supported
    assert supported("The company plans to launch the product.",
                     ["The company plans to launch the product."])


def test_multi_label_citation_cannot_hide_a_contradicting_paper():
    from grounding import verify_answer, NO_ANSWER
    labels = {
        "E1": "Smith found that the drug reduced pain in 40 patients.",
        "E2": "Lee found that the drug did not reduce pain in 200 patients.",
        "E3": "Wu found that the drug reduced pain in 80 patients.",
    }
    for leak in [
        "The drug reduced pain [E1, E2].",
        "Smith and Lee both found the drug reduced pain [E1, E2].",
        "Both studies found the drug did not reduce pain [E1, E2].",
    ]:
        assert verify_answer(leak, labels, 3)[0] == NO_ANSWER, leak
    for honest in [
        "The drug reduced pain [E1, E3].",
        "The drug reduced pain in 40 patients [E1].",
        "The drug did not reduce pain [E2].",
    ]:
        assert verify_answer(honest, labels, 3)[0] != NO_ANSWER, honest


def test_swapped_roles_with_regular_ed_verbs_are_rejected():
    # "predicted"/"affected"/"inhibited" are -ed forms of the stem, which the
    # role-swap check used to miss.
    assert not supported("Anxiety predicted later depression.",
                         ["Depression predicted later anxiety."])
    assert not supported("Stress inhibited growth hormone.",
                         ["Growth hormone inhibited stress."])
    assert not supported("Noise affected sleep quality.",
                         ["Sleep quality affected noise."])
    assert supported("Anxiety predicted later depression.",
                     ["Anxiety predicted later depression in adolescents."])


def test_recommend_against_not_flipped_to_recommend():
    src = "The authors recommend against adopting the policy."
    assert not supported("The authors recommend adopting the policy.", [src])
    assert supported("The authors recommend against adopting the policy.", [src])
    assert not supported("The authors recommend against adopting the policy.",
                         ["The authors recommend adopting the policy."])


def test_to_level_not_taken_from_starting_value():
    from grounding import supported
    assert not supported("Inflation fell to 3%.", ["Inflation fell from 3% to 2%."])
    assert supported("Unemployment fell to 4%.", ["Unemployment fell to 4% in 2020."])


def test_identical_and_unanimous_not_added_to_weaker_source():
    from grounding import supported
    assert not supported("Performance was identical across groups.",
                         ["Performance was similar across groups."])
    assert not supported("The panel was unanimous in its decision.",
                         ["The panel agreed in its decision."])
    assert supported("Performance was identical across groups.",
                     ["Performance was identical across the two groups."])
