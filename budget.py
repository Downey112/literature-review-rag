"""
budget.py
---------
A daily limit on what the app's own AI key may spend, shared by everyone who
uses the app, so open uploads can't run up a surprise bill.

make_llm() attaches BudgetCallback to every model it creates. Before a call is
sent, its likely cost is set aside; when the reply arrives, that is replaced by
the real cost from the reply's token counts. If the likely cost doesn't fit in
what is left today, AllowanceUsedUp is raised and nothing is sent. A visitor
who adds their own key is not counted here.

The count lives in memory: it starts again at midnight (Malaysia time), and
also when the app itself restarts.
"""

import math
import threading
from datetime import datetime, timedelta, timezone

from langchain_core.callbacks import BaseCallbackHandler

MALAYSIA = timezone(timedelta(hours=8))

# RM per 1 million tokens for ilmu-glm-5.3, from
# https://docs.ilmu.ai/docs/models/pricing.md (read 2026-12-25).
PRICE_IN_RM = 5.15
PRICE_OUT_RM = 16.05
# About 20 papers a day: a 15-page paper cost RM 0.10 when measured.
DAILY_BUDGET_RM = 2.0

# For the likely cost of a call before its real token counts are known. On the
# high side, so several calls at once can't slip past the limit together.
CHARS_PER_TOKEN = 3.5
EXPECTED_OUTPUT_TOKENS = 3000
# The longest answer make_llm() allows, so one runaway reply stays cheap.
MAX_OUTPUT_TOKENS = 10_000
# The longest request for one paper: 40,000 characters of text plus the prompt.
PAPER_CHARACTERS = 45_000
# A call this old was cut off without reporting back. It is counted as spent.
STALE_AFTER = timedelta(minutes=15)


class AllowanceUsedUp(Exception):
    """The next AI call doesn't fit in today's shared allowance."""


def amount(value, default: float) -> float:
    """A setting as a number of 0 or more; the default if it isn't one."""
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) and number >= 0 else default


class DailyBudget:
    """Today's spending on the app's own key, safe to use from many threads."""

    def __init__(self, limit_rm, price_in_rm=PRICE_IN_RM, price_out_rm=PRICE_OUT_RM, now=None):
        self.limit = amount(limit_rm, DAILY_BUDGET_RM)
        self._price_in = amount(price_in_rm, PRICE_IN_RM)
        self._price_out = amount(price_out_rm, PRICE_OUT_RM)
        self._now = now or (lambda: datetime.now(MALAYSIA))
        self._lock = threading.Lock()
        self._day = self._now().date()
        self._spent = 0.0
        self._held = {}  # call id -> (cost set aside, when it started)
        self._expired = {}  # stale call id -> cost already counted for it

    def cost(self, tokens_in: float, tokens_out: float) -> float:
        return (tokens_in * self._price_in + tokens_out * self._price_out) / 1_000_000

    def likely_cost(self, characters: int) -> float:
        """The cost to set aside for a request of this length."""
        return self.cost(characters / CHARS_PER_TOKEN, EXPECTED_OUTPUT_TOKENS)

    def _committed(self) -> float:
        """Spent plus set aside, after a new day or stale calls are handled."""
        now = self._now()
        if now.date() != self._day:
            self._day, self._spent = now.date(), 0.0
            self._expired.clear()
        for call_id, (cost, started) in list(self._held.items()):
            if now - started > STALE_AFTER:
                del self._held[call_id]
                self._expired[call_id] = cost
                self._spent += cost
        return self._spent + sum(cost for cost, _ in self._held.values())

    def hold(self, call_id, cost: float) -> None:
        """Set aside a call's likely cost, or refuse the call."""
        with self._lock:
            if self._committed() + cost > self.limit:
                raise AllowanceUsedUp("Today's shared AI allowance is used up.")
            self._held[call_id] = (cost, self._now())

    def settle(self, call_id, cost: float | None = None) -> None:
        """Replace what was set aside by the real cost (None: keep the guess)."""
        with self._lock:
            self._committed()
            counted = self._expired.pop(call_id, 0.0)
            held, _ = self._held.pop(call_id, (counted, None))
            self._spent += (held if cost is None else cost) - counted

    def release(self, call_id) -> None:
        """The call failed before it cost anything."""
        with self._lock:
            self._held.pop(call_id, None)

    def fits(self, cost: float) -> bool:
        with self._lock:
            return self._committed() + cost <= self.limit

    def used_up(self) -> bool:
        """True when one more paper would no longer fit."""
        return not self.fits(self.likely_cost(PAPER_CHARACTERS))

    def share_left(self) -> float:
        """What is left of today's allowance, from 1.0 (all) to 0.0."""
        if self.limit <= 0 or self.used_up():
            return 0.0
        with self._lock:
            return max(0.0, 1 - self._committed() / self.limit)


def _token_counts(response) -> tuple[int, int] | None:
    """(tokens in, tokens out) from a LangChain reply, or None if not given."""
    try:
        usage = response.generations[0][0].message.usage_metadata
        if usage:
            return int(usage["input_tokens"]), int(usage["output_tokens"])
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        pass
    usage = (getattr(response, "llm_output", None) or {}).get("token_usage") or {}
    try:
        return int(usage["prompt_tokens"]), int(usage["completion_tokens"])
    except (KeyError, TypeError, ValueError):
        return None


class BudgetCallback(BaseCallbackHandler):
    """Counts every call of the model it is attached to."""

    # Without this LangChain only logs AllowanceUsedUp and sends the call.
    raise_error = True

    def __init__(self, budget: DailyBudget):
        self._budget = budget

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        del serialized, kwargs
        characters = sum(len(str(m.content)) for batch in messages for m in batch)
        self._budget.hold(run_id, self._budget.likely_cost(characters))

    def on_llm_end(self, response, *, run_id, **kwargs):
        del kwargs
        tokens = _token_counts(response)
        self._budget.settle(run_id, self._budget.cost(*tokens) if tokens else None)

    def on_llm_error(self, error, *, run_id, **kwargs):
        del kwargs
        # Refused requests (4xx) are free. After a timeout or server error the
        # work may have been done and billed, so the guess is kept.
        if 400 <= _status_code(error) < 500:
            self._budget.release(run_id)
        else:
            self._budget.settle(run_id)


# ---------------------------------------------------------------------------
# Errors that another try can't fix
# ---------------------------------------------------------------------------
def _status_code(error) -> int:
    code = getattr(error, "status_code", None)
    return code if isinstance(code, int) else 0


def stop_reason(error) -> str | None:
    """Why the AI can't be used at all, or None if another try may help.

    "allowance": today's shared allowance is used up
    "credit":    the AI provider says the key has no credit or quota left
    "key":       the AI provider does not accept the key
    """
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        # By name: the app reloads this module on every run, so the class that
        # was raised may be an older copy of the one here.
        if type(error).__name__ == "AllowanceUsedUp":
            return "allowance"
        code = _status_code(error)
        headers = getattr(getattr(error, "response", None), "headers", None) or {}
        billing = str(headers.get("x-ilmu-error-code") or "").startswith("billing.")
        if code == 402 or (code == 429 and billing):
            return "credit"
        if code in (401, 403):
            return "key"
        error = error.__cause__ or error.__context__
    return None


def without_key(text, key) -> str:
    """An error text that is safe to show: providers sometimes repeat the key."""
    return str(text).replace(key, "[key hidden]") if key else str(text)


def stop_message(reason: str, own_key: bool) -> str:
    """What to tell the visitor for a stop_reason."""
    if own_key:
        if reason == "key":
            return "Your API key was not accepted. Check it in the sidebar, or remove it."
        return (
            "Your own API key has no credit left. Top it up, or remove it in the "
            "sidebar to use the shared allowance."
        )
    carry_on = "To carry on now, add your own API key in the sidebar."
    if reason == "allowance":
        return (
            "Today's shared AI allowance is used up. It starts again at midnight "
            f"(Malaysia time). {carry_on}"
        )
    if reason == "credit":
        return f"The app's AI credit has run out. {carry_on}"
    return f"The app's AI service is not available right now. {carry_on}"
