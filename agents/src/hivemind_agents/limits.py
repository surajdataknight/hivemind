"""limits on messages sent through the chat service's web api, over all customers together: how many run at once, and
how many model calls they may use in a day (a day ends at the laptop's midnight). a message over a limit is refused
before any work: no model is asked and nothing is stored.

there is no limit per customer: the sign-in is made up, so anyone can sign in as any customer and such a limit would
not hold. tests and evaluation runs call the chat service directly and are not limited. the counts live in memory, so
a restart clears them; a run's model calls are counted when its reply is out (its ticket's words when they are
written), so the runs going on can pass the day's budget.
"""

import threading
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from collections.abc import Callable

from hivemind_agents.settings import BUSINESS_NAME

RUNNING_AT_ONCE = 3
MODEL_CALLS_A_DAY = 300  # about a third of the requests the two free flash-lite models give in a day
BUSY_WAIT_S = 5

BUSY = "I'm answering a lot of messages right now. Please try again in a moment."
DAY_USED = (f"I can't take more messages today. Please try again tomorrow, or use Help in the {BUSINESS_NAME} "
            "app.")


@dataclass(frozen=True)
class Refusal:
    detail: str          # in the customer's words
    retry_after_s: int


class Limits:
    def __init__(self, running_at_once: int = RUNNING_AT_ONCE, calls_a_day: int = MODEL_CALLS_A_DAY,
                 now: Callable[[], datetime] = lambda: datetime.now().astimezone()):
        self.running_at_once = running_at_once
        self.calls_a_day = calls_a_day
        self._now = now
        self._guard = threading.Lock()
        self._running = 0
        self._day: date | None = None
        self._calls = 0

    @property
    def running(self) -> int:
        return self._running

    @property
    def calls_today(self) -> int:
        with self._guard:
            self._roll(self._now())
            return self._calls

    def admit(self) -> Refusal | None:
        """lets one more message start, or says why not. every message let in must be followed by `finished`."""
        with self._guard:
            now = self._now()
            self._roll(now)
            if self._calls >= self.calls_a_day:
                midnight = datetime.combine(now.date() + timedelta(days=1), time(), now.tzinfo)
                return Refusal(DAY_USED, max(1, int((midnight - now).total_seconds())))
            if self._running >= self.running_at_once:
                return Refusal(BUSY, BUSY_WAIT_S)
            self._running += 1
            return None

    def finished(self, model_calls: int) -> None:
        """a message let in has ended, after this many model calls."""
        with self._guard:
            self._running -= 1
            self._roll(self._now())
            self._calls += model_calls

    def count(self, model_calls: int) -> None:
        """model calls made after their message had ended."""
        with self._guard:
            self._roll(self._now())
            self._calls += model_calls

    def _roll(self, now: datetime) -> None:
        if now.date() != self._day:
            self._day, self._calls = now.date(), 0
