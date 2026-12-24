"""the limits on messages sent through the web api: how many run at once, and the model calls they may use in a day."""

from datetime import datetime, timedelta, timezone

import pytest

from hivemind_agents import settings
from hivemind_agents.limits import BUSY, BUSY_WAIT_S, DAY_USED, Limits

IST = timezone(timedelta(hours=5, minutes=30))


class Clock:
    def __init__(self, at: datetime):
        self.at = at

    def __call__(self) -> datetime:
        return self.at


def test_no_more_than_the_limit_run_at_once():
    limits = Limits(running_at_once=2, calls_a_day=100)
    assert limits.admit() is None and limits.admit() is None
    refused = limits.admit()
    assert refused is not None and refused.detail == BUSY and refused.retry_after_s == BUSY_WAIT_S
    limits.finished(0)
    assert limits.running == 1 and limits.admit() is None


def test_the_days_model_calls_are_counted_when_a_message_ends_and_refuse_until_midnight():
    clock = Clock(datetime(2026, 12, 4, 22, 0, tzinfo=IST))
    limits = Limits(running_at_once=3, calls_a_day=10, now=clock)
    assert limits.admit() is None and limits.admit() is None
    limits.finished(6)
    limits.finished(5)  # both started under the budget, so the day can end a little over it
    assert limits.calls_today == 11 and limits.running == 0
    refused = limits.admit()
    assert refused is not None and refused.detail == DAY_USED and refused.retry_after_s == 2 * 3600
    clock.at += timedelta(hours=2)  # the laptop's midnight
    assert limits.calls_today == 0 and limits.admit() is None


def test_a_message_with_no_model_call_never_uses_the_budget():
    limits = Limits(running_at_once=1, calls_a_day=1)
    for _ in range(50):
        assert limits.admit() is None
        limits.finished(0)
    assert limits.calls_today == 0


def test_the_refusals_are_in_the_customers_words():
    for words in (BUSY, DAY_USED):
        assert words.endswith(".") and "limit" not in words.lower() and "model" not in words.lower()


def test_calls_made_after_a_message_ended_count_and_free_or_take_no_place():
    limits = Limits(running_at_once=1, calls_a_day=5)
    assert limits.admit() is None
    limits.finished(2)
    limits.count(2)
    assert (limits.calls_today, limits.running) == (4, 0)


def test_the_limits_come_from_the_environment_or_the_defaults(monkeypatch):
    monkeypatch.delenv("HM_RUNNING_AT_ONCE", raising=False)
    monkeypatch.setenv("HM_MODEL_CALLS_A_DAY", "")
    assert settings.screen_limits() == (3, 300)
    monkeypatch.setenv("HM_RUNNING_AT_ONCE", "5")
    monkeypatch.setenv("HM_MODEL_CALLS_A_DAY", "1000")
    assert settings.screen_limits() == (5, 1000)
    for bad in ("0", "-1", "lots", "2.5"):
        monkeypatch.setenv("HM_RUNNING_AT_ONCE", bad)
        with pytest.raises(RuntimeError, match="HM_RUNNING_AT_ONCE"):
            settings.screen_limits()
