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
]
TRUE = [
    ("The effect was observed in mice.", "The effect was observed in mice but not in humans."),
    ("The method works on small datasets.", "The method works well on small datasets."),
    ("The approach is cheaper than the baseline.", "The approach is cheaper than the baseline."),
    ("The drug reduced mortality.", "The drug reduced mortality but did not change readmissions."),
]


@pytest.mark.parametrize("statement,source", FALSE)
def test_flipped_claims_rejected(statement, source):
    assert not supported(statement, [source])


@pytest.mark.parametrize("statement,source", TRUE)
def test_honest_claims_kept(statement, source):
    assert supported(statement, [source])
