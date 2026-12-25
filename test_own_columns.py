"""Tests for the visitor's own columns: names, prompts, and the app's screens."""

import pandas as pd
import pytest

import build_matrix
from conftest import Paper
from grounding import verify_columns
from own_columns import MAX_OWN_COLUMNS, MY_NOTES, NOT_IN_PAPER, clean_name, prompt_lines, usable
from test_app import ai_error
from test_budget import FakeModel

SLEEP = Paper("Sleep and exam scores")
APPS = Paper("Study apps in first year courses")
SETTING = "This page describes the setting of the study and the people who took part in it."


# --- names and prompts ------------------------------------------------------
@pytest.mark.parametrize(
    "typed,name",
    [("  Country  of\nstudy ", "Country of study"), ('Cost {RM} | "total"', "Cost RM total"), ("x" * 99, "x" * 60),
     ("=SUM(A1:A9)", "SUM(A1:A9)"), ("_evidence", "evidence"), ("Study\x07design", "Study design")],
)
def test_typed_names_become_short_plain_titles(typed, name):
    assert clean_name(typed) == name


def test_names_the_matrix_already_has_are_left_out():
    names, messages = usable(["Theory", "results", "theory", "123", "Country"], taken=["Results", "Year"])
    assert names == ["Theory", "Country"]
    assert len(messages) == 2 and "results" in messages[0]
    assert len(usable([f"Column {n}" for n in "abcdefgh"], taken=[])[0]) == MAX_OWN_COLUMNS


def test_the_ai_is_told_what_to_look_for_but_never_about_the_notes():
    lines = prompt_lines(["Theory", "Halal status", MY_NOTES])
    assert "framework the study is based on" in lines
    assert "what the paper says about: Halal status" in lines
    assert MY_NOTES not in lines


def test_a_column_the_ai_forgot_can_still_be_filled():
    quote = "We surveyed 120 nurses in two public hospitals."
    raw = {"sample": [{"claim": quote, "quote": quote, "page": 1}], "Theory": []}
    cells, _, _ = verify_columns(raw, ["Sample", "Theory", "Country"], [(1, quote)])
    assert cells["Sample"].startswith("We surveyed 120 nurses")
    assert cells["Theory"] == NOT_IN_PAPER and cells["Country"] == ""


def test_the_prompt_only_grows_when_there_are_columns():
    def sent(columns):
        model = FakeModel(sent=[])
        build_matrix.extract_fields_llm(model, "A paper about braces {like this} and 5% more. " * 9, own_columns=columns)
        return model.sent[0][0].content

    assert "extra keys" not in sent([]) and "extra keys" not in sent([MY_NOTES])
    with_theory = sent(["Theory"])
    assert '- "Theory": the theory' in with_theory
    assert with_theory.index("extra keys") < with_theory.index("--- PAPER TEXT START ---")


# --- in the app ----------------------------------------------------------------
def answers(papers, **own):
    """The pretend AI also fills these columns, each with a sentence it quotes."""
    def reply(prompt):
        said = next(p for p in papers if p.title in prompt).extraction()
        for name, sentence in own.items():
            if f'- "{name}"' in prompt:
                said[name] = sentence and [{"claim": sentence, "quote": sentence, "page": 1}]
        return said
    return reply


def choose(app, *names):
    app.find("multiselect", "Extra columns").set_value(list(names))
    return app.run()


def test_a_chosen_and_a_typed_column_are_filled_with_the_upload(app):
    app.replies(answers([SLEEP], **{"Theory": SETTING, "Halal status": []})).run()
    choose(app, "Theory", "Halal status").upload(SLEEP)
    row = app.state.extra_rows[0]
    assert row["Theory"].startswith(SETTING.rstrip(".")) and "(p. 1)" in row["Theory"]
    assert row["Halal status"] == NOT_IN_PAPER
    assert len(app.calls) == 1  # no extra AI call
    assert "10 fields extracted per paper" in app.text("caption")


def test_papers_added_earlier_are_filled_with_one_call_each(app):
    papers = [SLEEP, APPS]
    app.replies(answers(papers, Theory=SETTING)).run().upload(*papers)
    choose(app, "Theory")
    app.click("Fill the new columns for 2 papers")
    assert len(app.calls) == 4
    assert all(row["Theory"].startswith("This page") for row in app.state.extra_rows)
    assert app.state.matrix_evidence[SLEEP.file_name]["Results"]  # the old quotes are still there
    assert not [b for b in app.at.button if "Fill the new" in b.label]


def test_filling_stops_when_the_ai_has_no_credit(app):
    papers = [SLEEP, APPS]
    app.replies(answers(papers)).run().upload(*papers)
    choose(app, "Theory")
    app.replies(lambda prompt: ai_error(402)).click("Fill the new columns for 2 papers")
    assert len(app.calls) == 3
    assert "AI credit has run out" in app.text("warning")


def test_my_notes_never_reach_the_ai_and_need_no_filling(app):
    app.replies(answers([SLEEP])).run().upload(SLEEP)
    choose(app, MY_NOTES)
    assert not [b for b in app.at.button if "Fill the new" in b.label]
    assert MY_NOTES in app.at.session_state.own_columns


def test_a_saved_matrix_brings_its_columns_back(app):
    saved = pd.DataFrame([{"No.": 1, "Title": "An older paper", "Results": "Fine.", "Theory": "TAM", "Halal status": "Yes"}])
    box = next(b for b in app.run().at.file_uploader if "saved matrix" in b.label)
    box.set_value(("matrix.csv", saved.to_csv(index=False).encode(), "text/csv"))
    app.run()
    assert app.state.own_columns == ["Theory", "Halal status"]
    assert app.state.extra_rows[0]["Theory"] == "TAM"
    assert not [b for b in app.at.button if "Fill the new" in b.label]  # its PDF isn't here


def load_saved(app, columns):
    saved = pd.DataFrame([{"No.": 1, "Title": "An older paper", "Results": "Fine.", **columns}])
    box = next(b for b in app.run().at.file_uploader if "saved matrix" in b.label)
    box.set_value(("matrix.csv", saved.to_csv(index=False).encode(), "text/csv"))
    return app.run()


def test_saved_columns_that_do_not_fit_can_be_chosen_later(app):
    load_saved(app, {f"Topic {c}": c for c in "abcdefgh"})
    assert app.state.own_columns == [f"Topic {c}" for c in "abcdef"]
    choose(app, "Topic h")
    assert app.state.own_columns == ["Topic h"] and app.state.extra_rows[0]["Topic h"] == "h"


def test_two_saved_columns_never_overwrite_each_other(app):
    load_saved(app, {"Study [design]": "one", "Study design": "two"})
    row = app.state.extra_rows[0]
    assert sorted(v for k, v in row.items() if k.startswith("Study")) == ["one", "two"]


def test_a_cell_emptied_by_hand_is_not_filled_again(app):
    app.replies(answers([SLEEP], Theory=SETTING)).run().upload(SLEEP)
    app.at.session_state.matrix_edits = {SLEEP.file_name: {"Theory": ""}}
    choose(app, "Theory")
    assert not [b for b in app.at.button if "Fill the new" in b.label]


def test_a_column_that_is_taken_away_keeps_its_text(app):
    app.replies(answers([SLEEP], Theory=SETTING)).run()
    choose(app, "Theory").upload(SLEEP)
    choose(app)
    assert app.state.own_columns == []
    choose(app, "Theory")
    assert app.state.extra_rows[0]["Theory"].startswith("This page") and len(app.calls) == 1


def test_the_table_shows_the_columns_after_the_fixed_ones(app):
    app.replies(answers([SLEEP], Theory=SETTING)).run()
    choose(app, "Theory", MY_NOTES).upload(SLEEP)
    columns = list(app.at.dataframe[0].value.columns)
    assert columns[-5:] == ["Limitations", "Research Gap", "Theory", MY_NOTES, "Source_file"]
