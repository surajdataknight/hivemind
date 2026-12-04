"""l7 fault injection (blueprint 11.1): while hivemind works a case, the business makes one fault through its fault
switch, at each of its calls in turn: busy (503), no answer, the answer lost after the work, the work done twice, and
the business down from that call to the end of the message. then the business is back, the sweep runs twice, and the
customer writes once more. three cases: a missing item refunded, a cancellation, and a ring claim that goes to a
person with a ticket. the real graph and business on the test database, scripted models; waits between tries are 0.

passes when nothing is paid or ticketed twice; a one-call fault comes out right at once; with the business down, no
case is left acting once the business is back and the sweep has run, and the case comes out right by the customer's
next message at the latest. about 250 runs, several minutes: runs only with --l7.
"""

from datetime import timedelta

import pytest

from hivemind_agents import backend_client, scheduler
from hivemind_agents.capabilities import action_gateway, escalation
from hivemind_agents.sweep import Sweep
from scripted import NO_EXTRA_CHECKS, careful_sheet, draft, issue
from test_sweep import (MADE_IN_TESTS, cancellation, leases_run_out, line_of, missing_item, money,  # noqa: F401
                        order_status, words_of)

pytestmark = [pytest.mark.db, pytest.mark.l7]

MAX_CALLS = 22  # the most business calls any of the three cases makes in one message, with room to spare
ONE_CALL = ("busy", "no_answer", "answer_lost", "twice")
RIGHT_WORDS = {"refund": {"refunded", "already_refunded"}, "cancel": {"cancelled"},
               "person": {"waiting_for_person", "already_with_person", "already_recorded"}}


def ring_claim(data, model):
    """a ring member says an item never came; the records say it did: a person and a ticket"""
    fault = data.fault("fraud_ring", "false_claim")
    words = words_of(line_of(data, fault["order_id"], fault["claim"]["skus"][0]))

    def queue() -> None:
        model.intakes[:] = [draft(issues=[issue("item_missing_or_wrong", order_id=fault["order_id"], items=[words])],
                                  sentiment="negative"), NO_EXTRA_CHECKS]
        model.reconciles[:] = [careful_sheet] * 4
    return fault["customer_id"], f"The {words} never came in {fault['order_id']}. Refund me.", queue, None


def scenario(name, data, model):
    if name == "refund":
        return (*missing_item(data, model), None)
    if name == "cancel":
        customer, order_id, text, queue = cancellation(data, model)
        return customer, text, queue, order_id
    return ring_claim(data, model)


def snapshot(chat, rows, order_id) -> dict:
    cases = rows(f"select state from support.cases where case_id in ({MADE_IN_TESTS}) order by created_at")
    return {"said": [m["kind"] for m in chat.stored()[1:] if m["role"] == "assistant"],
            "states": [c["state"] for c in cases],
            "refunds": len(money(rows)),
            "tickets": len(rows(f"select 1 from support.tickets where case_id in ({MADE_IN_TESTS})")),
            "order": order_status(rows, order_id) if order_id else None}


def right(name: str, snap: dict) -> bool:
    if "error" in snap or not snap["said"]:
        return False
    said = set(snap["said"])
    if name == "refund":
        return snap["refunds"] == 1 and snap["states"][-1:] == ["RESOLVED"] and bool(said & RIGHT_WORDS[name])
    if name == "cancel":
        return snap["refunds"] == 1 and snap["order"] == "CANCELLED" and bool(said & RIGHT_WORDS[name])
    return (snap["tickets"] == 1 and "AWAITING_HUMAN" in snap["states"] and snap["refunds"] == 0
            and bool(said & RIGHT_WORDS[name]))


@pytest.fixture
def faults(backend_http, monkeypatch):
    """the business's fault switch, with no wait between hivemind's tries"""
    monkeypatch.setenv("HM_FAULTS", "on")
    monkeypatch.setattr(backend_client, "WAITS", (0.0, 0.0))
    monkeypatch.setattr(action_gateway, "WAITS", (0.0, 0.0))
    monkeypatch.setattr(escalation, "WAITS", (0.0, 0.0))
    monkeypatch.setattr(scheduler, "backoff", lambda attempt, rng: 0.0)

    def switch(kind: str, at: int) -> None:
        response = backend_http.put("/_faults", json={"kind": kind, "at": at})
        assert response.status_code == 200, response.text

    def clear() -> dict:
        return backend_http.delete("/_faults").json()
    yield switch, clear
    clear()


def first_message(name, data, model, chat_as, faults, kind, at):
    customer, text, queue, order_id = scenario(name, data, model)
    switch, clear = faults
    chat = chat_as(customer)
    queue()
    switch(kind, at)
    error = None
    try:
        chat.say(text)
    except Exception as exc:  # noqa: BLE001
        error = repr(exc)[:200]
    seen = clear()
    return chat, text, queue, order_id, seen, error


@pytest.mark.parametrize("name", ["refund", "cancel", "person"])
def test_with_no_fault_each_case_is_right_at_once(name, data, model, rows, chat_as, faults):
    chat, _, _, order_id, seen, error = first_message(name, data, model, chat_as, faults, "busy", 10_000)
    assert error is None
    assert right(name, snapshot(chat, rows, order_id))
    assert seen["hit"] is None
    assert len(seen["calls"]) <= MAX_CALLS, "the case makes more business calls than the suite tries: raise MAX_CALLS"


@pytest.mark.parametrize("at", range(MAX_CALLS))
@pytest.mark.parametrize("kind", ["busy", "no_answer", "answer_lost", "twice", "down"])
@pytest.mark.parametrize("name", ["refund", "cancel", "person"])
def test_a_fault_at_each_call(name, kind, at, data, model, rows, service, chat_as, faults, leases_run_out):
    chat, text, queue, order_id, seen, error = first_message(name, data, model, chat_as, faults, kind, at)
    if seen["hit"] is None:
        pytest.skip(f"the case makes {len(seen['calls'])} business calls")
    first = snapshot(chat, rows, order_id)
    leases_run_out()
    queue()
    Sweep(service, older_than=timedelta(0)).sweep_once()
    Sweep(service, older_than=timedelta(0)).sweep_once()
    after_sweep = snapshot(chat, rows, order_id)
    queue()
    try:
        chat.say(text)
        again = snapshot(chat, rows, order_id)
    except Exception as exc:  # noqa: BLE001
        again = {"error": repr(exc)[:200]}
    where = f"{kind} at {seen['hit']}: first {first}, error {error}; after the sweep {after_sweep}; again {again}"

    for snap in (first, after_sweep, again):
        assert "error" in snap or (snap["refunds"] <= 1 and snap["tickets"] <= 1), f"done twice. {where}"
    if kind in ONE_CALL:
        assert right(name, first) and first["said"][-1] != "pending_system", f"not right at once. {where}"
    else:
        assert "ACTIONING" not in after_sweep["states"], f"left acting after the business came back. {where}"
        assert right(name, first) or right(name, after_sweep) or right(name, again), f"never right. {where}"
