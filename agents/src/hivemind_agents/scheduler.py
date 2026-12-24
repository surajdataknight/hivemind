"""the DAG scheduler: which checks are ready, which are blocked, the case's budgets, and how one check runs.

the graph runs the checks in waves (graph.py): each wave is the checks whose checks are all done, at most MAX_PARALLEL
side by side. each check has its own time limit, never past the case's clock. nothing is dropped silently: a check
that cannot run is recorded as blocked (a check it needs did not finish), not_run (the case ran out of its budget) or
timeout (no answer in time).
"""

import contextvars
import dataclasses
import random
import threading
from collections.abc import Callable

from hivemind_agents.backend_client import BackendError
from hivemind_agents.capabilities.registry import Capability, CheckInput
from hivemind_agents.contracts import Finding, Task, TaskOutcome

MAX_PARALLEL = 5
TASK_SECONDS = 8.0      # one try of one check (deadline_ms 8000)
# the case's budgets, counted from the start of its plan
CASE_SECONDS = 60.0     # wall clock for the automated path
MAX_MODEL_CALLS = 25
MAX_TOKENS = 80_000     # input plus output
READ_TRIES = 3          # a read-only check that hits a backend error or a timeout is tried this many times in all


def key(case_id: str, task_id: str) -> str:
    return f"{case_id}/{task_id}"


def _done(outcomes: dict[str, TaskOutcome], task_id: str) -> bool:
    outcome = outcomes.get(task_id)
    return outcome is not None and outcome.status == "done"


def ready(tasks: list[Task], outcomes: dict[str, TaskOutcome]) -> list[Task]:
    """checks not decided yet whose checks all finished, in the plan's order."""
    return [t for t in tasks if t.task_id not in outcomes and all(_done(outcomes, d) for d in t.depends_on)]


def blocked(tasks: list[Task], outcomes: dict[str, TaskOutcome]) -> list[Task]:
    """checks not decided yet that wait on a check which did not finish."""
    return [t for t in tasks if t.task_id not in outcomes
            and any(d in outcomes and not _done(outcomes, d) for d in t.depends_on)]


def out_of_time(started: float | None, now: float) -> bool:
    return started is not None and now - started > CASE_SECONDS


def seconds_left(started: float | None, now: float) -> float:
    """the time one try of a check may take: its own limit, never past the case's clock."""
    if started is None:
        return TASK_SECONDS
    return max(0.0, min(TASK_SECONDS, CASE_SECONDS - (now - started)))


def over_budget(started: float | None, now: float, calls_used: int, tokens_used: int) -> str | None:
    """why no further wave may start, or None. checks already running finish; the rest are not run."""
    if out_of_time(started, now):
        return "out of time"
    if calls_used > MAX_MODEL_CALLS:
        return f"over the budget of {MAX_MODEL_CALLS} model calls"
    if tokens_used > MAX_TOKENS:
        return f"over the budget of {MAX_TOKENS} tokens"
    return None


def backoff(attempt: int, rng: random.Random) -> float:
    """seconds to wait before the next try: 0.5 s, then 1 s, with jitter so retries do not come in step."""
    return 0.5 * (2 ** (attempt - 1)) * (0.5 + rng.random())


class _TooLate(Exception):
    """a try that gave no answer within its time."""


def _one_try(task: Task, capability: Capability, check: CheckInput, seconds: float) -> list[Finding]:
    """one try in a thread of its own, waited for up to `seconds`. a try given up on has its backend client closed,
    so a late read adds no proof; its answer is thrown away."""
    client = check.backend.for_case(check.case.case_id) if check.backend is not None else None
    mine = dataclasses.replace(check, backend=client, stop=threading.Event())
    box: dict = {}
    finished = threading.Event()

    def work():
        try:
            box["result"] = capability.run(task, mine)
        except BaseException as exc:  # handed back to the scheduler's thread below
            box["error"] = exc
        finally:
            finished.set()

    context = contextvars.copy_context()  # the check's spans nest under its own span
    threading.Thread(target=context.run, args=(work,), name=f"check-{task.task_id}", daemon=True).start()
    if not finished.wait(seconds):
        mine.stop.set()
        if client is not None:
            client.close()
        raise _TooLate(f"no answer within {seconds:g} s")
    if "error" in box:
        raise box["error"]
    return box["result"]


def run_task(task: Task, capability: Capability, check: CheckInput, sleep: Callable[[float], None],
             rng: random.Random, deadline: Callable[[], float] = lambda: TASK_SECONDS) -> TaskOutcome:
    """runs one check. a backend error or a timeout on a read-only check is tried again after a jittered wait, while
    the case has time; any other error is a bug and is raised, so the run ends with the "having trouble" reply rather
    than a guess. `deadline` gives the seconds one try may take."""
    attempts = 0
    while True:
        seconds = deadline()
        if seconds <= 0:
            return TaskOutcome(task_id=task.task_id, status="timeout", error="the case ran out of time",
                               attempts=attempts)
        attempts += 1
        try:
            findings = _one_try(task, capability, check, seconds)
        except _TooLate as late:
            if not capability.read_only or attempts >= READ_TRIES:
                return TaskOutcome(task_id=task.task_id, status="timeout", error=str(late), attempts=attempts)
            sleep(backoff(attempts, rng))
            continue
        except BackendError as exc:
            if not capability.read_only or attempts >= READ_TRIES:
                return TaskOutcome(task_id=task.task_id, status="error", error=str(exc), attempts=attempts)
            sleep(backoff(attempts, rng))
            continue
        if any(f.task_id != task.task_id or f.case_id != check.case.case_id for f in findings):
            return TaskOutcome(task_id=task.task_id, status="error", attempts=attempts,
                               error="a finding named another check or case")
        return TaskOutcome(task_id=task.task_id, status="done", findings=findings, attempts=attempts)
