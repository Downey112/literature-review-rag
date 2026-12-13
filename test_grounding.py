"""Tests for grounding.py: nothing unproven reaches the matrix or the chat."""

import unittest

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
