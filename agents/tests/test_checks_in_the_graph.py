"""the check planner, the scheduler and the checks inside the case graph, on the real backend and the test database. a
missing-item case runs its checks side by side and posts their findings with proof; the checks are stand-ins
registered for the test."""

import pytest

from hivemind_agents import scheduler, settings
from hivemind_agents.backend_client import BackendError
from hivemind_agents.capabilities import investigators
from hivemind_agents.capabilities.planner import CHECKS
from hivemind_agents.capabilities.registry import Capability
from hivemind_agents.case_store import CaseStore
from hivemind_agents.contracts import Finding
from scripted import draft, issue

pytestmark = [pytest.mark.db]

MISSING = CHECKS["item_missing_or_wrong"]


def reading(name: str, fail: bool = False, slow: bool = False) -> Capability:
    """a check that reads the case's order, and says what it read, with the read as its proof. a slow
    check waits until it is told its answer is not wanted (or 5 s) before it reads."""

    def run(task, check):
        if fail:
            raise BackendError(f"{name}: http 500")
        if slow and check.stop.wait(5):
            return []
        body = check.backend.order(check.case.order_id)
        return [Finding(case_id=check.case.case_id, task_id=task.task_id, capability=name,
                        type=f"{name}.checked", claim=f"{name} read the order", evidence_refs=[body["evidence_id"]],
                        confidence="high")]

    return Capability(name=name, description=f"reads the order for {name}", params=("order_id",),
                      scopes=frozenset({"orders:read:self"}), run=run)


@pytest.fixture
def checks(monkeypatch):
    def install(failing=(), slow=()):
        for name in MISSING:
            monkeypatch.setitem(investigators.CHECKS, name,
                                reading(name, fail=name in failing, slow=name in slow))

    return install


def findings_of(case_id: str) -> list[Finding]:
    store = CaseStore(settings.agent_conninfo())
    try:
        return store.findings(case_id)
    finally:
        store.close()


def say_missing_item(chat_as, data, model):
    """the customer reports a missing item; the model answers the intake."""
    fault = data.fault("missing_item", "store_miss")
    model.intakes.append(draft(issues=[issue("item_missing_or_wrong", order_id=fault["order_id"], items=["butter"])],
                               sentiment="negative"))
    done = chat_as(fault["customer_id"]).say(f"Butter was missing from my order {fault['order_id']}. Refund please.")
    return done, fault


def span_named(spans, name):
    return [s for s in spans.get_finished_spans() if s.name == name]


def test_the_planned_checks_run_and_their_findings_are_kept(chat_as, data, model, cases, checks, spans, live):
    checks()
    done, fault = say_missing_item(chat_as, data, model)
    assert done["message"]["kind"] == "waiting_for_person"
    assert done["llm_calls"] == 3  # the intake, the injection check and the ticket's summary
    (case,) = cases()
    assert (case["state"], case["order_id"]) == ("AWAITING_HUMAN", fault["order_id"])
    assert sorted(f.capability for f in findings_of(case["case_id"])) == sorted(MISSING)
    assert span_named(spans, "check_planner")[0].attributes["hivemind.plan.checks"] == len(MISSING)


def test_a_check_that_keeps_failing_blocks_only_the_check_that_needs_it(chat_as, data, model, cases, checks, spans,
                                                                       monkeypatch, live):
    monkeypatch.setattr(scheduler, "backoff", lambda attempt, rng: 0.0)
    checks(failing=("customer_history",))
    done, _ = say_missing_item(chat_as, data, model)
    assert done["message"]["kind"] == "waiting_for_person"
    (case,) = cases()
    assert {f.capability for f in findings_of(case["case_id"])} == {"order", "inventory_store", "delivery"}
    (history,) = span_named(spans, "check customer_history")
    assert history.attributes["hivemind.check.status"] == "error"
    assert history.attributes["hivemind.check.attempts"] == scheduler.READ_TRIES
    assert span_named(spans, "check risk") == []  # risk needs the history: blocked, never run
    assert span_named(spans, "scheduler")[-1].attributes["hivemind.checks.done"] == 3


def test_a_case_over_its_token_budget_runs_no_further_checks(chat_as, data, model, cases, checks, spans,
                                                              monkeypatch, live):
    monkeypatch.setattr(scheduler, "MAX_TOKENS", -1)  # nothing left to spend when the first checks are due
    checks()
    done, _ = say_missing_item(chat_as, data, model)
    assert done["message"]["kind"] == "waiting_for_person"
    (case,) = cases()
    assert case["state"] == "AWAITING_HUMAN"
    assert findings_of(case["case_id"]) == []
    assert not [s for s in spans.get_finished_spans() if s.name.startswith("check ")]
    stopped = [s.attributes.get("hivemind.plan.stopped") for s in span_named(spans, "scheduler")]
    assert "over the budget of -1 tokens" in stopped


def test_a_check_with_no_answer_in_time_is_recorded_and_the_rest_go_on(chat_as, data, model, cases, checks, spans,
                                                                       monkeypatch, live):
    monkeypatch.setattr(scheduler, "TASK_SECONDS", 0.3)
    monkeypatch.setattr(scheduler, "backoff", lambda attempt, rng: 0.0)
    checks(slow=("delivery",))
    done, _ = say_missing_item(chat_as, data, model)
    assert done["message"]["kind"] == "waiting_for_person"
    (case,) = cases()
    assert sorted(f.capability for f in findings_of(case["case_id"])) == sorted(set(MISSING) - {"delivery"})
    (delivery,) = span_named(spans, "check delivery")
    assert delivery.attributes["hivemind.check.status"] == "timeout"
    assert delivery.attributes["hivemind.check.attempts"] == scheduler.READ_TRIES
