"""The statement checker must stay this good (see benchmark/README.md).

If a change makes one of these fail, the change is not an improvement: fix the
change. Never lower a number here, and never edit the benchmark, to make a
change pass. Raise the numbers when the checker gets better.
"""

import json
import os
import sys

import pytest

import entail
from grounding import supported, verify_extraction

sys.path.insert(0, "benchmark")
import run  # noqa: E402

# (true statements kept, false statements blocked), at least
WITH_MODEL = {"matrix": (0.89, 0.98), "chat": (0.88, 0.98)}
RULES_ONLY = {"matrix": (0.74, 0.70), "chat": (0.70, 0.70)}


@pytest.fixture(scope="module")
def judge():
    model = entail.load()
    if model is None and os.environ.get("CI"):
        pytest.fail("the checker model must load here: these are the tests that matter")
    if model is None:
        pytest.skip("the checker model could not be downloaded here")
    return model


def check(path, judge, floors):
    tally, wrong = run.score(run.load("unseen"), path, judge)
    kept, blocked = run.share(tally, "true"), run.share(tally, "false")
    shown = "\n".join(r["statement"] for r in wrong if not r["true"])
    assert kept >= floors[0], f"only {kept:.1%} of true statements kept"
    assert blocked >= floors[1], f"only {blocked:.1%} of false statements blocked:\n{shown}"


@pytest.mark.parametrize("path", ["matrix", "chat"])
def test_with_the_model(path, judge):
    check(path, judge, WITH_MODEL[path])


@pytest.mark.parametrize("path", ["matrix", "chat"])
def test_rules_alone(path):
    check(path, None, RULES_ONLY[path])


# (false claim, page text, the part the AI quotes)
HALF_TRUTHS = [
    ("Aspirin reduces mortality in older patients.",
     "The hypothesis that aspirin reduces mortality in older patients remains untested.",
     "aspirin reduces mortality in older patients"),
    ("Aspirin reduced mortality.",
     "A previous trial found that aspirin reduced mortality. Our trial found no mortality benefit in patients.",
     "Our trial found no mortality benefit in patients."),
    ("Drug A achieved 90% and Drug B achieved 80%.",
     "Drug A achieved 80% and Drug B achieved 90%.", "Drug A achieved 80% and Drug B achieved 90%."),
    ("The treatment group showed improved survival.",
     "The control group showed improved survival over time.", "The control group showed improved survival over time."),
    ("We analyzed 100 samples.",
     "We collected 100 samples and analyzed 60 samples.", "We collected 100 samples and analyzed 60 samples."),
]


@pytest.mark.parametrize("claim,page,quote", HALF_TRUTHS)
def test_half_truths_become_the_papers_own_sentence(claim, page, quote, judge):
    raw = {"Results": [{"claim": claim, "quote": quote, "page": 1}]}
    _, evidence, _ = verify_extraction(raw, [(1, page)], judge=judge, quote_instead=True)
    assert evidence["Results"][0]["own_words"]


@pytest.mark.parametrize("claim,sources", [
    ("Aspirin reduced mortality in children", ["Aspirin reduced mortality in adults.", "Aspirin did not reduce mortality in children."]),
    ("Drug A reduced blood pressure", ["Drug A reduced mortality.", "Drug B reduced blood pressure."]),
    ("Both drugs reduced mortality", ["Drug A reduced mortality.", "Drug B did not reduce mortality."]),
])
def test_two_papers_can_not_be_mixed_up(claim, sources, judge):
    assert not supported(claim + ".", sources, judge=judge)


def test_malay_papers_are_protected_too(judge):
    with (run.HERE / "malay.jsonl").open(encoding="utf-8") as lines:
        rows = [json.loads(line) for line in lines]
    proven, wrong, lost = 0, [], []
    for row in rows:
        for said in (row["true"], row["false"]):
            raw = {"Results": [{"claim": said, "quote": row["source"], "page": 1}]}
            _, evidence, _ = verify_extraction(raw, [(1, row["source"])], judge=judge, quote_instead=True)
            shown = evidence["Results"]
            if not shown:
                lost.append(said)
            elif not shown[0].get("own_words"):
                proven += said == row["true"]
                wrong += [said] if said == row["false"] else []
    assert not wrong and not lost
    assert proven >= 10  # the others are shown as the paper's own sentence


def test_every_trick_is_still_blocked(judge):
    with (run.HERE / "tricks.jsonl").open(encoding="utf-8") as lines:
        tricks = [json.loads(line) for line in lines]
    leaks = [t["statement"] for t in tricks if supported(t["statement"], [t["source"]], judge=judge)]
    assert not leaks, "\n".join(leaks)


def test_long_sentence_keeps_the_part_that_is_true(judge):
    # A claim that is one part of a long sentence scored just under the old bar.
    source = (
        "In a randomized trial of 240 adults, daily exercise reduced systolic blood "
        "pressure by 8 mmHg compared with usual care after 12 weeks. Adverse events were rare and mild."
    )
    raw = {"Results": [{"claim": "Exercise reduced systolic blood pressure by 8 mmHg.", "quote": source, "page": 1}]}
    _, evidence, _ = verify_extraction(raw, [(1, source)], judge=judge)
    assert evidence["Results"]
    raw["Results"][0]["claim"] = "Exercise reduced diastolic blood pressure by 8 mmHg."
    _, evidence, _ = verify_extraction(raw, [(1, source)], judge=judge)
    assert not evidence["Results"]
