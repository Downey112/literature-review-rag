import pytest

from checks import has_inference, result_flags


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("[Inferred] One dataset was used.", True),
        ("Not stated by the authors.", False),
        (None, False),
        (float("nan"), False),
        ("", False),
    ],
)
def test_has_inference(text, expected):
    assert has_inference(text) is expected


def test_highest_metric_is_reported():
    text = (
        "The Random Forest classifier achieved 98.91% before and 99% "
        "accuracy after up-sampling, with overall accuracy of 99.09% (p. 9)."
    )
    flags = result_flags(text)
    assert len(flags) == 1 and "99.09%" in flags[0]


def test_ordinary_accuracy_has_no_flag():
    assert result_flags("XGBoost achieved 79.67% accuracy (p. 12).") == []


def test_no_quantitative_results_flag():
    text = "No quantitative experimental results (e.g., accuracy or performance metrics) are reported."
    assert "The paper reports no measurable results." in result_flags(text)


def test_decimal_auc_flag():
    assert any("0.995" in flag for flag in result_flags("AUC of 0.995"))


def test_p_values_years_pages_and_counts_are_ignored():
    assert result_flags("p < 0.001 ... 2023 ... (p. 5) ... 100 customers ... ratio 100:36.") == []


def test_page_citation_is_removed_before_no_numbers_check():
    flags = result_flags("Customer satisfaction was high among most respondents (p. 4).")
    assert flags and "No numbers reported" in flags[0]


def test_high_percentage_needs_a_nearby_metric():
    assert result_flags("98% of customers stayed with the operator (p. 2).") == []


def test_high_percentage_near_metric_is_flagged():
    assert any("99.5%" in flag for flag in result_flags("accuracy of 99.5% (p. 7)"))


def test_decimal_metric_and_missing_results():
    assert result_flags("The model's F1 score was 0.98.")
    assert result_flags(None) == []
    assert result_flags(float("nan")) == []
    assert result_flags("") == []
    assert result_flags("unknown") == []


def test_no_results_phrase_is_not_repeated_as_no_numbers():
    flags = result_flags("No quantitative experimental results are reported in this design paper.")
    assert flags == ["The paper reports no measurable results."]
