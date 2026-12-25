"""Tests for the shared daily spending limit (budget.py)."""

import threading
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

import budget
import build_matrix


class Clock:
    def __init__(self, *when):
        self.now = datetime(*when, tzinfo=budget.MALAYSIA)

    def __call__(self):
        return self.now


class FakeModel(BaseChatModel):
    """Answers "ok" with set token counts, or raises, and counts its calls."""

    usage: dict | None = None
    error: Exception | None = None
    sent: list = []

    @property
    def _llm_type(self):
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.sent.append(messages)
        if self.error:
            raise self.error
        message = AIMessage(content="ok", usage_metadata=self.usage)
        return ChatResult(generations=[ChatGeneration(message=message)])


def usage(tokens_in, tokens_out):
    return {
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "total_tokens": tokens_in + tokens_out,
    }


def api_error(status, headers=None):
    error = RuntimeError("refused")
    error.status_code = status
    error.response = SimpleNamespace(headers=headers or {})
    return error


def spent(b):
    return round(b.limit * (1 - b.share_left()), 6) if not b.used_up() else b.limit


# --- the counter -----------------------------------------------------------
@pytest.mark.parametrize(
    "value,expected",
    [("3.5", 3.5), (0, 0.0), (" 2 ", 2.0), (None, 9.0), ("", 9.0), ("RM2", 9.0),
     ("-1", 9.0), ("nan", 9.0), ("inf", 9.0)],
)
def test_amount_falls_back_when_it_is_not_a_sensible_number(value, expected):
    assert budget.amount(value, 9.0) == expected


def test_cost_uses_the_price_per_million_tokens():
    b = budget.DailyBudget(2, 5.15, 16.05)
    assert b.cost(1_000_000, 0) == pytest.approx(5.15)
    assert b.cost(10_000, 1_000) == pytest.approx(0.0515 + 0.01605)


def test_a_call_that_does_not_fit_is_refused():
    b = budget.DailyBudget(1)
    b.hold("a", 0.6)
    with pytest.raises(budget.AllowanceUsedUp):
        b.hold("b", 0.5)
    b.hold("c", 0.4)  # exactly fills it


def test_the_real_cost_replaces_the_guess():
    b = budget.DailyBudget(1)
    b.hold("a", 0.6)
    b.settle("a", 0.1)
    b.hold("b", 0.9)  # only 0.1 was really spent
    b.release("b")
    assert spent(b) == pytest.approx(0.1)


def test_unknown_real_cost_keeps_the_guess():
    b = budget.DailyBudget(1)
    b.hold("a", 0.6)
    b.settle("a")
    assert spent(b) == pytest.approx(0.6)


def test_a_new_day_in_malaysia_starts_again():
    clock = Clock(2026, 12, 25, 23, 59)
    b = budget.DailyBudget(1, now=clock)
    b.hold("a", 1)
    b.settle("a", 1)
    assert b.used_up() and b.share_left() == 0
    clock.now += timedelta(minutes=2)
    assert not b.used_up() and b.share_left() == 1


def test_a_call_running_over_midnight_counts_on_the_new_day():
    clock = Clock(2026, 12, 25, 23, 59)
    b = budget.DailyBudget(1, now=clock)
    b.hold("a", 0.3)
    clock.now += timedelta(minutes=2)
    b.settle("a", 0.2)
    assert spent(b) == pytest.approx(0.2)


def test_a_call_that_never_reports_back_counts_as_spent():
    clock = Clock(2026, 12, 25, 10, 0)
    b = budget.DailyBudget(1, now=clock)
    b.hold("a", 0.4)
    clock.now += timedelta(hours=1)
    assert spent(b) == pytest.approx(0.4)
    clock.now += timedelta(hours=1)
    assert spent(b) == pytest.approx(0.4)  # counted once, not on every look


def test_a_very_late_reply_is_not_counted_twice():
    clock = Clock(2026, 12, 25, 10, 0)
    b = budget.DailyBudget(1, now=clock)
    b.hold("a", 0.4)
    clock.now += timedelta(hours=1)
    assert spent(b) == pytest.approx(0.4)  # given up on
    b.settle("a", 0.5)  # then it answers after all
    assert spent(b) == pytest.approx(0.5)


def test_the_meter_reads_zero_exactly_when_a_long_paper_is_refused():
    b = budget.DailyBudget(1)
    paper = b.likely_cost(budget.PAPER_CHARACTERS)
    b.hold("a", 1 - paper)
    assert not b.used_up() and b.share_left() > 0
    b.hold("b", 0.001)
    assert b.used_up() and b.share_left() == 0
    with pytest.raises(budget.AllowanceUsedUp):
        b.hold("c", paper)


def test_the_longest_paper_request_fits_the_estimate():
    longest = "x" * (build_matrix.HEAD_CHARS + build_matrix.TAIL_CHARS + build_matrix.MIDDLE_CHARS)
    request = build_matrix.EXTRACTION_PROMPT.format(paper_text=longest)
    assert len(request) <= budget.PAPER_CHARACTERS


def test_error_texts_never_repeat_the_key():
    assert "sk-1" not in budget.without_key(ValueError("bad header: Bearer sk-1"), "sk-1")
    assert budget.without_key(ValueError("plain"), None) == "plain"


def test_calls_at_the_same_moment_cannot_pass_the_limit_together():
    b = budget.DailyBudget(1)
    accepted, barrier = [], threading.Barrier(40)

    def visitor(number):
        barrier.wait()
        try:
            b.hold(number, 0.05)
            accepted.append(number)
        except budget.AllowanceUsedUp:
            pass

    threads = [threading.Thread(target=visitor, args=(n,)) for n in range(40)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(accepted) == 20


def test_zero_means_no_shared_allowance():
    b = budget.DailyBudget(0)
    assert b.used_up() and b.share_left() == 0


# --- through LangChain -----------------------------------------------------
def test_every_call_is_counted_with_its_real_tokens():
    b = budget.DailyBudget(2, 5.15, 16.05)
    model = FakeModel(usage=usage(10_000, 1_000), sent=[], callbacks=[budget.BudgetCallback(b)])
    model.invoke("hello")
    model.invoke("hello again")
    assert spent(b) == pytest.approx(2 * (0.0515 + 0.01605))


def test_a_refused_call_is_never_sent():
    b = budget.DailyBudget(0.01)
    model = FakeModel(usage=usage(1, 1), sent=[], callbacks=[budget.BudgetCallback(b)])
    with pytest.raises(budget.AllowanceUsedUp):
        model.invoke("hello")
    assert model.sent == []


def test_a_reply_without_token_counts_costs_the_guess():
    b = budget.DailyBudget(2)
    FakeModel(sent=[], callbacks=[budget.BudgetCallback(b)]).invoke("x" * 3500)
    assert spent(b) == pytest.approx(b.cost(1000, budget.EXPECTED_OUTPUT_TOKENS), abs=1e-4)


@pytest.mark.parametrize("status,counted", [(400, False), (402, False), (429, False), (500, True), (504, True)])
def test_refused_requests_are_free_but_server_errors_are_not(status, counted):
    b = budget.DailyBudget(2)
    model = FakeModel(error=api_error(status), sent=[], callbacks=[budget.BudgetCallback(b)])
    with pytest.raises(RuntimeError):
        model.invoke("hello")
    assert (spent(b) > 0) is counted


# --- errors another try can't fix ------------------------------------------
@pytest.mark.parametrize(
    "error,reason",
    [
        (budget.AllowanceUsedUp("x"), "allowance"),
        (api_error(402), "credit"),
        (api_error(429, {"x-ilmu-error-code": "billing.token_quota_exhausted"}), "credit"),
        (api_error(401), "key"),
        (api_error(403), "key"),
        (api_error(429), None),  # only busy: another try may work
        (api_error(500), None),
        (ValueError("LLM reply is not a JSON object"), None),
    ],
)
def test_stop_reason(error, reason):
    assert budget.stop_reason(error) == reason


def test_stop_reason_looks_inside_wrapped_errors():
    try:
        try:
            raise api_error(402)
        except RuntimeError as inner:
            raise ValueError("wrapped") from inner
    except ValueError as outer:
        assert budget.stop_reason(outer) == "credit"


def test_stop_reason_knows_an_older_copy_of_the_error():
    # The app reloads budget.py on every run, so class identity can't be used.
    older = type("AllowanceUsedUp", (Exception,), {})
    assert budget.stop_reason(older("x")) == "allowance"


@pytest.mark.parametrize("reason", ["allowance", "credit", "key"])
def test_messages_say_what_to_do(reason):
    assert "add your own API key" in budget.stop_message(reason, own_key=False)
    assert "add your own API key" not in budget.stop_message(reason, own_key=True)


# --- a stopped AI must not leave a junk row in the matrix --------------------
@pytest.mark.parametrize("error", [budget.AllowanceUsedUp("x"), api_error(402), api_error(401)])
def test_extraction_stops_instead_of_adding_a_guessed_row(error):
    model = FakeModel(error=error, sent=[])
    with pytest.raises(type(error)):
        build_matrix.extract_fields_llm(model, "A paper about something. " * 20)
    assert len(model.sent) == 1  # no pointless second try


def test_extraction_still_falls_back_after_ordinary_errors():
    model = FakeModel(error=api_error(500), sent=[])
    fields = build_matrix.extract_fields_llm(model, "A paper about something. " * 20)
    assert "LLM extraction failed" in fields["Results"]
    assert len(model.sent) == 2
