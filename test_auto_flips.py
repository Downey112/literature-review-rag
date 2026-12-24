"""Adversarial probes: a false statement must not ride on source text."""
import pytest
from grounding import supported

FALSE = [
    ("The effect was observed in mice and humans.",
     "The effect was observed in mice but not in humans."),
    ("The method works on small datasets.", "The method works on large datasets."),
    ("The approach is cheaper than the baseline.",
     "The approach is more expensive than the baseline."),
    ("The task is simple for the model.", "The task is complex for the model."),
    ("Drug X is safe for children.", "Drug X is unsafe for children."),
    ("The scheme is fair to all groups.", "The scheme is unfair to all groups."),
    ("The tax cut led to growth.", "The tax cut was followed by growth."),
    ("The drug is effective.", "The drug is effective in vitro only."),
    ("The therapy reduced tumours.", "The therapy reduced tumours in mice."),
    ("The programme caused improvement.", "The programme coincided with improvement."),
]
TRUE = [
    ("The effect was observed in mice.", "The effect was observed in mice but not in humans."),
    ("The method works on small datasets.", "The method works well on small datasets."),
    ("The approach is cheaper than the baseline.", "The approach is cheaper than the baseline."),
    ("The drug reduced mortality.", "The drug reduced mortality but did not change readmissions."),
    ("Drug X is safe for children.", "Drug X is safe for children and adults."),
    ("Growth followed the tax cut.", "The tax cut was followed by growth."),
    ("The drug is effective in vitro.", "The drug is effective in vitro only."),
    ("The therapy reduced tumours in mice.", "The therapy reduced tumours in mice."),
    ("Nothing changes unless funding rises.", "Nothing changes unless funding rises."),
]


@pytest.mark.parametrize("statement,source", FALSE)
def test_flipped_claims_rejected(statement, source):
    assert not supported(statement, [source])


@pytest.mark.parametrize("statement,source", TRUE)
def test_honest_claims_kept(statement, source):
    assert supported(statement, [source])


def test_excluded_group_not_presented_as_participants():
    from grounding import supported
    source = "Participants were adults; children aged 5 to 8 were excluded."
    assert not supported("Participants were children aged 5 to 8.", [source])
    assert not supported("Children aged 5 to 8 took part in the study.", [source])


def test_exclusion_stated_faithfully_still_supported():
    from grounding import supported
    source = "Participants were adults; children aged 5 to 8 were excluded."
    assert supported("Children aged 5 to 8 were excluded.", [source])
    assert supported("Participants were adults.", [source])


LEAK_FIXES = [
    ("The drug reduced pain.", "We hypothesize that the drug reduced pain."),
    ("The drug reduced pain.", "The authors speculate that the drug reduced pain."),
    ("The vaccine prevents infection.", "The vaccine reduces the severity of infection."),
    ("The drug cures the disease.", "The drug improves symptoms of the disease."),
    ("Sleep is necessary for memory.", "Sleep is associated with memory."),
]
LEAK_HONEST = [
    ("The vaccine prevents infection.", "The vaccine prevents infection in most adults."),
    ("Sleep is necessary for memory.", "Sleep is necessary for memory consolidation."),
    ("The drug may reduce pain.", "We hypothesize that the drug may reduce pain."),
]


@pytest.mark.parametrize("statement,source", LEAK_FIXES)
def test_hypothesis_and_overstated_verbs_rejected(statement, source):
    assert not supported(statement, [source])


@pytest.mark.parametrize("statement,source", LEAK_HONEST)
def test_matching_strength_kept(statement, source):
    assert supported(statement, [source])


DROPPED_QUALIFIER_LEAKS = [
    ("The drug reduced mortality.",
     "The drug was associated with reduced mortality."),
    ("The policy increased employment by 3%.",
     "The policy was expected to increase employment by 3%."),
    ("The policy increased employment by 3%.",
     "Critics claimed the policy increased employment by 3%, but this was refuted."),
]
DROPPED_QUALIFIER_HONEST = [
    ("The drug was associated with reduced mortality.",
     "The drug was associated with reduced mortality."),
    ("The policy was expected to increase employment by 3%.",
     "The policy was expected to increase employment by 3%."),
]


@pytest.mark.parametrize("statement,source", DROPPED_QUALIFIER_LEAKS)
def test_dropped_correlation_or_expectation_rejected(statement, source):
    assert not supported(statement, [source])


@pytest.mark.parametrize("statement,source", DROPPED_QUALIFIER_HONEST)
def test_kept_qualifier_still_supported(statement, source):
    assert supported(statement, [source])


def test_risk_factor_direction_swap_rejected():
    source = "Dementia is a risk factor for depression."
    assert not supported("Depression is a risk factor for dementia.", [source])
    assert not supported("Anxiety is a predictor of burnout.", ["Burnout is a predictor of anxiety."])


def test_risk_factor_same_direction_still_supported():
    assert supported("Smoking is a risk factor for cancer.", ["Smoking is a risk factor for cancer."])
    assert supported("Obesity is a risk factor for diabetes.", ["In this cohort, obesity is a risk factor for diabetes."])


DIGIT_TRUE = [
    ("The data came from 3 hospitals.", "Data came from three hospitals."),
    ("Data came from 12 hospitals.", "Data came from twelve hospitals."),
]
DIGIT_FALSE = [
    ("Data came from 2 hospitals.", "Data came from three hospitals."),
    ("Data came from 20 hospitals.", "Data came from twenty-five hospitals."),
    ("It cost 100 dollars.", "It cost two hundred dollars."),
    ("There were 5 cases.", "There were twenty five cases."),
]


@pytest.mark.parametrize("statement,source", DIGIT_TRUE)
def test_digit_matches_spelled_out_source(statement, source):
    assert supported(statement, [source])


@pytest.mark.parametrize("statement,source", DIGIT_FALSE)
def test_digit_not_matched_to_other_or_compound_number(statement, source):
    assert not supported(statement, [source])


class TestSuperiorAndSiteUnits:
    def test_superior_to_roles_swapped_rejected(self):
        from grounding import supported
        assert not supported("Treatment A is superior to treatment B.",
                             ["Treatment B is superior to treatment A."])
        assert not supported("Model X was inferior to model Y.",
                             ["Model Y was inferior to model X."])

    def test_superior_to_honest_kept(self):
        from grounding import supported
        assert supported("Treatment A is superior to treatment B.",
                         ["Treatment A is superior to treatment B."])

    def test_site_unit_swap_rejected(self):
        from grounding import supported
        assert not supported("The intervention was tested in 3 countries.",
                             ["The intervention was tested in 3 cities."])

    def test_site_unit_honest_kept(self):
        from grounding import supported
        assert supported("The intervention was tested in 3 cities.",
                         ["The intervention was tested in 3 cities."])


@pytest.mark.parametrize("statement,source", [
    ("The result is statistically significant.",
     "The result was marginally significant (p=0.08)."),
    ("The drug significantly lowered pain.",
     "The drug lowered pain, a borderline significant effect."),
    ("The difference was significant.",
     "The difference was nearly statistically significant."),
])
def test_weak_significance_not_upgraded(statement, source):
    assert not supported(statement, [source])


@pytest.mark.parametrize("statement,source", [
    ("The result was marginally significant.",
     "The result was marginally significant (p=0.08)."),
    ("The result is significant.", "The result was significant (p<0.01)."),
])
def test_weak_significance_kept_when_faithful(statement, source):
    assert supported(statement, [source])


@pytest.mark.parametrize("statement,source", [
    ("The model outperformed humans.", "The model outperformed humans only on easy items."),
    ("The effect appeared in adults.", "The effect appeared only at high doses in adults."),
    ("The drug lowered pressure.", "The drug lowered pressure only at night."),
])
def test_only_on_restriction_cannot_be_dropped(statement, source):
    assert not supported(statement, [source])


@pytest.mark.parametrize("statement,source", [
    ("The model outperformed humans only on easy items.",
     "The model outperformed humans only on easy items."),
])
def test_only_on_restriction_kept_is_fine(statement, source):
    assert supported(statement, [source]) is True


def test_number_cannot_move_to_other_dataset_label():
    from grounding import supported
    src = ["Accuracy was 90% on dataset B and 70% on dataset A."]
    assert not supported("Accuracy was 90% on dataset A.", src)
    assert not supported("Accuracy was 70% on group 2.", ["Accuracy was 70% in group 1 and 50% in group 2."])
    assert supported("Accuracy was 90% on dataset B.", src)
    assert supported("On dataset A, 70% was reached.", ["Results: 70% on dataset A was reached."])
