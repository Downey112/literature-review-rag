"""A condition in the source must not be dropped from a claim."""
import pytest
from grounding import supported


@pytest.mark.parametrize("statement,source", [
    ("Results were robust.", "Results were robust only under strong assumptions."),
    ("The method works.", "The method works unless data are noisy."),
    ("The method works.", "The method works provided that data are clean."),
    ("The drug is effective.", "The drug is effective if taken early."),
])
def test_dropped_condition_is_rejected(statement, source):
    assert not supported(statement, [source])


@pytest.mark.parametrize("statement,source", [
    ("Results were robust under strong assumptions.", "Results were robust only under strong assumptions."),
    ("The drug is effective if taken early.", "The drug is effective if taken early."),
    ("The method works only if data are clean.", "The method works only if data are clean."),
])
def test_kept_condition_is_accepted(statement, source):
    assert supported(statement, [source])
