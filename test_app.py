"""The app from the visitor's side: upload, ask, run out of allowance."""

from types import SimpleNamespace

import pytest
import requests

import entail
from conftest import Paper

SLEEP = Paper("Sleep and exam scores")
APPS = Paper("Study apps in first year courses")
MUSIC = Paper("Music while revising")


def ai_error(status):
    error = RuntimeError(f"HTTP {status}")
    error.status_code = status
    return error


def accept_keys(monkeypatch, status=200):
    asked = []

    def get(url, headers=None, timeout=None, **kwargs):
        asked.append((url, headers["Authorization"]))
        return SimpleNamespace(status_code=status)

    monkeypatch.setattr(requests, "get", get)
    return asked


# --- the normal path -------------------------------------------------------
def test_upload_fills_the_matrix_and_the_chat_answers(app):
    app.papers(SLEEP, APPS).run().upload(SLEEP, APPS)
    assert app.titles == [SLEEP.title, APPS.title]
    assert "(p. 2)" in app.state.extra_rows[0]["Results"]
    app.ask("What did planning the week change?")
    answer = app.state.messages[-1]["content"]
    assert "8 points higher" in answer and "[No. 1]" in answer


def test_a_wrong_summary_becomes_the_papers_own_sentence(app):
    def reply(prompt):
        said = SLEEP.extraction()
        said["Results"][0]["claim"] = "Students who planned their week failed the final test."
        return said

    app.replies(reply).run().upload(SLEEP)
    results = app.state.extra_rows[0]["Results"]
    assert results.startswith("“") and SLEEP.said["Results"].rstrip(".") in results
    assert "failed" not in results
    assert "are the paper's own words" in app.text("caption")


def test_without_the_checker_only_the_papers_own_sentences_are_shown(app, monkeypatch):
    monkeypatch.setattr(entail, "load", lambda: None)
    app.papers(SLEEP).run().upload(SLEEP)
    results = app.state.extra_rows[0]["Results"]
    assert results.startswith("“") and SLEEP.said["Results"].rstrip(".") in results
    app.run()
    assert "shows the papers' own sentences instead" in app.text("info")


def test_every_call_uses_up_some_of_the_shared_allowance(app):
    app.papers(SLEEP).run()
    assert "100% left" in app.at.sidebar.get("progress")[0].proto.text
    app.upload(SLEEP)
    # One call of 10,000 + 1,000 tokens is RM 0.068 of RM 2.
    assert "97% left" in app.at.sidebar.get("progress")[0].proto.text


@pytest.mark.parametrize("load,says", [
    (lambda: (lambda premise, statement: (0.99, 0.0)), "search and statement checker are ready"),
    (lambda: None, "statement checker is NOT working"),
])
def test_the_self_test_tells_if_the_models_work(app, monkeypatch, load, says):
    monkeypatch.setattr(entail, "load", load)
    app.at.query_params["selftest"] = "1"
    assert says in app.run().text("caption")


# --- the shared allowance is used up ----------------------------------------
def test_nothing_is_sent_when_the_allowance_is_used_up(app, monkeypatch):
    monkeypatch.setenv("DAILY_BUDGET_RM", "0")
    app.papers(SLEEP, APPS).run().upload(SLEEP, APPS)
    assert app.calls == [] and app.titles == []
    assert "shared AI allowance is used up" in app.text("warning")
    assert "not added yet" in app.text("markdown")


def test_own_key_brings_in_the_waiting_papers(app, monkeypatch):
    monkeypatch.setenv("DAILY_BUDGET_RM", "0")
    asked = accept_keys(monkeypatch)
    app.papers(SLEEP, APPS).run().upload(SLEEP, APPS)
    app.find("text_input", "ILMU API key").input("  my-own-key ")
    app.click("Use this key")
    assert asked == [("https://api.ilmu.ai/v1/models", "Bearer my-own-key")]
    assert app.titles == [SLEEP.title, APPS.title]
    assert {call["key"] for call in app.calls} == {"my-own-key"}
    assert not app.at.warning
    # Going back to the shared key stops the use of the visitor's key.
    app.click("Remove my key")
    assert app.state.own_api_key == ""


@pytest.mark.parametrize(
    "key,status,says",
    [("wrong-key", 401, "not accepted"), ("", 200, "Paste a key"), ("két pasted", 200, "doesn't look like")],
)
def test_a_bad_own_key_is_not_used(app, monkeypatch, key, status, says):
    accept_keys(monkeypatch, status)
    app.papers(SLEEP).run()
    app.find("text_input", "ILMU API key").input(key)
    app.click("Use this key")
    assert says in app.text("error")
    assert app.state.own_api_key == ""


# --- the AI provider stops answering ----------------------------------------
def test_running_out_of_credit_stops_after_one_failed_paper(app):
    app.papers(SLEEP, APPS, MUSIC).run().upload(SLEEP)
    app.replies(lambda prompt: ai_error(402)).upload(SLEEP, APPS, MUSIC)
    assert app.titles == [SLEEP.title]
    assert len(app.calls) == 2  # one good, one refused, the third not tried
    assert "AI credit has run out" in app.text("warning")
    # Topped up again: both waiting papers come in with one click.
    app.papers(SLEEP, APPS, MUSIC).click("Try all again")
    assert app.titles == [SLEEP.title, APPS.title, MUSIC.title]
    assert not app.at.warning


def test_the_chat_still_shows_passages_without_the_ai(app):
    app.papers(SLEEP).run().upload(SLEEP)
    app.replies(lambda prompt: ai_error(402)).ask("What did planning the week change?")
    answer = app.state.messages[-1]
    assert "AI credit has run out" in answer["content"]
    assert "describes the setting of the study" in answer["content"]  # a passage
    assert answer["sources"] == [SLEEP.file_name]


def test_compare_says_why_it_stopped(app):
    app.papers(SLEEP, APPS).run().upload(SLEEP, APPS)
    app.replies(lambda prompt: ai_error(402)).click("Compare papers")
    assert "Could not compare the papers. The app's AI credit has run out" in app.text("warning")


def test_an_ordinary_error_still_offers_another_try(app):
    app.papers(SLEEP, APPS).run().upload(SLEEP, APPS)
    app.replies(lambda prompt: ai_error(500)).click("Compare papers")
    assert "Try again" in app.text("error")
