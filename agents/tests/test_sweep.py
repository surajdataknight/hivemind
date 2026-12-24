"""a process that dies mid-case, and the sweep that finishes what it left.

a death is a BaseException at one point of a run: from then on the dead run makes no call, writes nothing and lets
go of no lease (a killed process runs none of its finally blocks). then a new process starts (a new chat service, a
new pool for the paused cases), as after a restart, on the same database.
"""

import time
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from hivemind_agents import replies, settings, ticket_graph
from hivemind_agents.api import create_app
from hivemind_agents.backend_client import BackendClient, BackendError
from hivemind_agents.capabilities import escalation
from hivemind_agents.case_store import CaseStore
from hivemind_agents.chat import ChatService, Deps
from hivemind_agents.contracts import IntentHint
from hivemind_agents.relay import Relay
from hivemind_agents.store import ChatStore
from hivemind_agents.sweep import Sweep
from hivemind_agents.ticket_graph import TicketContext, Tickets, checkpoint_pool
from hivemind_backend import db
from scripted import ScriptedModel, draft, issue
from test_tickets_in_the_graph import case_state, decide, later, ring_claim, ticket_of

pytestmark = [pytest.mark.db]

MADE_IN_TESTS = "select case_id from support.cases where created_at >= (select now from public.sim_clock)"


class Killed(BaseException):
    """the process died here"""


class Death:
    """where the process dies: ("before" or "after", an operation of the business, "llm" or "findings")"""

    def __init__(self):
        self.at: tuple[str, str] | None = None
        self.dead = False

    def check(self) -> None:
        if self.dead:
            raise Killed()

    def due(self, when: str, name: str) -> None:
        if self.at == (when, name):
            self.at, self.dead = None, True
            raise Killed()

    def revive(self) -> None:
        self.at, self.dead = None, False


@pytest.fixture
def death(monkeypatch):
    d = Death()
    call, release, findings = BackendClient._call, CaseStore.release, CaseStore.add_findings
    add_message, generate, stream = ChatStore.add_message, ScriptedModel.generate, ScriptedModel.stream

    def _call(self, operation, method, path, **kwargs):
        d.check()
        state = (kwargs.get("body") or {}).get("state")
        name = f"{operation}:{state}" if operation == "moveCase" else operation
        d.due("before", name)
        result = call(self, operation, method, path, **kwargs)
        d.due("after", name)
        return result

    def _release(self, case_id):
        if not d.dead:
            release(self, case_id)

    def _findings(self, lease, found):
        d.check()
        findings(self, lease, found)
        d.due("after", "findings")

    def _add_message(self, *args, **kwargs):
        d.check()
        return add_message(self, *args, **kwargs)

    def _generate(self, *args, **kwargs):
        d.check()
        d.due("before", "llm")
        return generate(self, *args, **kwargs)

    def _stream(self, *args, **kwargs):
        d.check()
        return stream(self, *args, **kwargs)

    monkeypatch.setattr(BackendClient, "_call", _call)
    monkeypatch.setattr(CaseStore, "release", _release)
    monkeypatch.setattr(CaseStore, "add_findings", _findings)
    monkeypatch.setattr(ChatStore, "add_message", _add_message)
    monkeypatch.setattr(ScriptedModel, "generate", _generate)
    monkeypatch.setattr(ScriptedModel, "stream", _stream)
    return d


@pytest.fixture
def restart(service, backend_http, tracer, death):
    """a new process on the same database; the dead one keeps its leases"""
    made: list[Tickets] = []

    def new_process() -> ChatService:
        death.revive()
        old = service.deps
        tickets = Tickets(TicketContext(http=backend_http, store=old.store, tracer=tracer, verifier=old.verifier,
                                        llm=old.llm, retry_sleep=lambda s: None),
                          checkpoint_pool(settings.agent_conninfo()))
        made.append(tickets)
        return ChatService(Deps(http=backend_http, llm=old.llm, store=old.store, tracer=tracer,
                                verifier=old.verifier, tickets=tickets))
    yield new_process
    for tickets in made:
        tickets.close()


@pytest.fixture
def leases_run_out(test_db_name):
    """the dead run's leases run out (2 minutes)"""
    def run_out() -> None:
        with db.connect("admin", dbname=test_db_name) as conn:
            conn.execute("update agent.case_leases set expires_at = now() where expires_at > now()")
    return run_out


def sweep(service: ChatService) -> dict:
    return Sweep(service, older_than=timedelta(0)).sweep_once()


def line_of(data, order_id: str, sku: str) -> dict:
    return next(x for x in data.t["orders.order_lines"] if x["order_id"] == order_id and x["sku"] == sku)


def words_of(line: dict) -> str:
    """the item as a customer names it"""
    return line["name"].split("(")[0].split(" ", 1)[1].lower()


def missing_item(data, model):
    """a missing item the records prove: refunded to the card"""
    fault = data.fault("missing_item", "store_miss")
    words = words_of(line_of(data, fault["order_id"], fault["facts"]["missing"][0]["sku"]))

    def queue() -> None:
        model.intakes[:] = [draft(issues=[issue("item_missing_or_wrong", order_id=fault["order_id"], items=[words])],
                                  sentiment="negative")]
    return fault["customer_id"], f"The {words} was missing from my order {fault['order_id']}.", queue


def money(rows) -> list[dict]:
    return rows(f"select destination, amount_paise from refunds_wallet.refunds where case_id in ({MADE_IN_TESTS})")


def kinds(chat) -> list[tuple[str, str]]:
    return [(m["role"], m["kind"]) for m in chat.stored()[1:]]


def cut_off(chat, death, at: tuple[str, str], text: str) -> None:
    death.at = at
    with pytest.raises(Killed):
        chat.say(text)


# a message cut off part-way is run again by the sweep, and paid once

CUT_OFF_AT = {
    "before intake": (("before", "llm"), "refunded"),
    "case opened": (("after", "moveCase:INVESTIGATING"), "refunded"),
    "mid-wave, first findings posted": (("after", "findings"), "refunded"),
    "checks done, deciding": (("after", "moveCase:DECIDING"), "refunded"),
    "rules answered": (("after", "evaluateEligibility"), "refunded"),
    "acting, not paid": (("after", "moveCase:ACTIONING"), "refunded"),
    "paid, still acting": (("after", "refundToSource"), "already_refunded"),
    "paid and resolved, not told": (("after", "moveCase:RESOLVED"), "already_refunded"),
}


@pytest.mark.parametrize("where", list(CUT_OFF_AT))
def test_a_message_cut_off_is_answered_by_the_sweep_and_paid_once(where, chat_as, data, model, rows, death,
                                                                   restart, leases_run_out):
    at, answer = CUT_OFF_AT[where]
    customer, text, queue = missing_item(data, model)
    chat = chat_as(customer)
    queue()
    cut_off(chat, death, at, text)
    assert kinds(chat) == [("customer", "message")]
    fresh = restart()
    leases_run_out()
    queue()
    assert sweep(fresh) == {"carried_on": 0, "run_again": 1, "told": 0, "worked_again": 0}
    stored = chat.stored()
    assert kinds(chat) == [("customer", "message"), ("assistant", answer)]
    assert stored[2]["meta"]["reply_to"] == stored[1]["seq"]
    assert [m["destination"] for m in money(rows)] == ["source"]
    assert sweep(fresh) == {"carried_on": 0, "run_again": 0, "told": 0, "worked_again": 0}


def test_a_case_cut_off_while_acting_is_carried_on_by_the_next_message(chat_as, data, model, rows, death, restart,
                                                                         leases_run_out):
    """it used to stay ACTIONING for good: "I'm already looking into this" to every message"""
    customer, text, queue = missing_item(data, model)
    chat = chat_as(customer)
    queue()
    cut_off(chat, death, ("after", "moveCase:ACTIONING"), text)
    chat.service = restart()
    queue()
    assert chat.say(text)["message"]["kind"] == "case_busy"  # the dead run's lease still holds
    leases_run_out()
    queue()
    done = chat.say(text)
    assert (done["message"]["kind"], done["case_state"]) == ("refunded", "RESOLVED")
    assert len(money(rows)) == 1
    case_id = done["message"]["case_id"]
    moves = rows("select from_state, to_state, reason from support.case_events where case_id = %s and type = 'moved' "
                 "order by seq", case_id)
    assert ("ACTIONING", "PENDING_SYSTEM", "run_cut_off") in [(m["from_state"], m["to_state"], m["reason"])
                                                              for m in moves]


def test_already_looking_since_does_not_count_as_an_answer(chat_as, data, model, rows, death, restart,
                                                           leases_run_out):
    customer, text, queue = missing_item(data, model)
    chat = chat_as(customer)
    queue()
    cut_off(chat, death, ("after", "findings"), text)
    chat.service = fresh = restart()
    queue()
    assert chat.say(text)["message"]["kind"] == "case_busy"
    leases_run_out()
    queue()
    assert sweep(fresh)["run_again"] == 1
    assert kinds(chat)[-1] == ("assistant", "refunded") and len(money(rows)) == 1


def test_a_message_answered_since_is_left_alone(chat_as, data, model, rows, death, restart):
    customer, text, queue = missing_item(data, model)
    chat = chat_as(customer)
    queue()
    cut_off(chat, death, ("before", "llm"), text)
    chat.service = fresh = restart()
    queue()
    assert chat.say(text)["message"]["kind"] == "refunded"
    assert sweep(fresh) == {"carried_on": 0, "run_again": 0, "told": 0, "worked_again": 0}
    assert kinds(chat) == [("customer", "message"), ("customer", "message"), ("assistant", "refunded")]


def test_the_sweep_waits_for_the_dead_runs_lease(chat_as, data, model, death, restart, leases_run_out):
    customer, text, queue = missing_item(data, model)
    chat = chat_as(customer)
    queue()
    cut_off(chat, death, ("after", "moveCase:DECIDING"), text)
    fresh = restart()
    assert sweep(fresh)["run_again"] == 0
    leases_run_out()
    queue()
    assert sweep(fresh)["run_again"] == 1


def test_a_message_waits_a_leases_time_and_one_a_day_old_is_left_alone(chat_as, data, model, death, restart,
                                                                         test_db_name):
    customer, text, queue = missing_item(data, model)
    chat = chat_as(customer)
    queue()
    cut_off(chat, death, ("before", "llm"), text)
    fresh = restart()
    kept = Sweep(fresh)

    def written(ago: timedelta) -> None:
        with db.connect("admin", dbname=test_db_name) as conn:
            conn.execute("update agent.messages set created_at = now() - %s where conversation_id = %s "
                         "and role = 'customer'", (ago, chat.conversation_id))
    assert kept.sweep_once()["run_again"] == 0  # kept just now: its run may still be going, in another process
    written(timedelta(days=2))
    assert kept.sweep_once()["run_again"] == 0
    written(timedelta(minutes=3))
    queue()
    assert kept.sweep_once()["run_again"] == 1


def test_a_message_is_run_again_once_at_most(chat_as, data, model, death, restart):
    customer, text, queue = missing_item(data, model)
    chat = chat_as(customer)
    queue()
    cut_off(chat, death, ("before", "llm"), text)
    fresh = restart()
    queue()
    death.at = ("before", "llm")
    with pytest.raises(Killed):  # the new process dies too, while running it again
        sweep(fresh)
    again = restart()
    queue()
    assert sweep(again) == {"carried_on": 0, "run_again": 0, "told": 0, "worked_again": 0}
    assert kinds(chat) == [("customer", "message")]


def test_a_chat_working_on_a_message_now_is_left_for_the_next_sweep(chat_as, data, model, death, restart):
    customer, text, queue = missing_item(data, model)
    chat = chat_as(customer)
    queue()
    cut_off(chat, death, ("before", "llm"), text)
    fresh = restart()
    lock = fresh.lock_for(chat.conversation_id)
    lock.acquire()
    try:
        assert sweep(fresh)["run_again"] == 0
    finally:
        lock.release()
    queue()
    assert sweep(fresh)["run_again"] == 1


def test_a_button_press_is_run_again_with_its_button_and_no_model(chat_as, data, model, death, restart,
                                                                  leases_run_out):
    order = data.live_order("OUT_FOR_DELIVERY")
    chat = chat_as(order["customer_id"])
    death.at = ("after", "openCase")
    with pytest.raises(Killed):
        chat.say("where is my order", IntentHint(case_type="where_is_my_order", order_id=order["order_id"]))
    fresh = restart()
    leases_run_out()
    assert sweep(fresh)["run_again"] == 1
    assert kinds(chat)[-1] == ("assistant", "order_status") and model.calls == []


# a paused case cut off between two saves is carried on from the last one


def approve(backend_http, rows, case_id: str, line: dict) -> None:
    decide(backend_http, ticket_of(rows, case_id)["ticket_id"],
           {"decision": "approve", "way": "wallet_credit",
            "parts": [{"part": f"line:{line['line_no']}", "amount_paise": line["qty"] * line["unit_paise"]}]})


@pytest.mark.parametrize("at", [("after", "moveCase:ACTIONING"), ("after", "creditWallet")],
                         ids=["approved, not paid", "approved and paid, not told"])
def test_an_approval_cut_off_while_acting_is_carried_on_and_paid_once(at, chat_as, data, model, rows, service,
                                                                       backend_http, death, restart):
    chat, done, fault, line = ring_claim(chat_as, data, model)
    case_id = done["message"]["case_id"]
    approve(backend_http, rows, case_id, line)
    death.at = at
    with pytest.raises(Killed):
        Relay(service.deps.tickets).poll_once()
    chat.service = fresh = restart()
    Relay(fresh.deps.tickets).poll_once()  # the event comes again; the case is not waiting, so it moves on
    model.intakes[:] = [draft(issues=[issue("item_missing_or_wrong", order_id=fault["order_id"],
                                            items=[words_of(line)])])]
    assert chat.say("any news on it?")["message"]["kind"] == "case_busy"  # the approval is the paused case's
    seen = chat.stored()[-1]["seq"]
    assert case_state(rows, case_id) == "ACTIONING"
    assert sweep(fresh)["carried_on"] == 1
    assert [m["kind"] for m in later(chat, seen)] == ["person_refunded"]
    assert case_state(rows, case_id) == "RESOLVED" and ticket_of(rows, case_id)["status"] == "CLOSED"
    assert [m["destination"] for m in money(rows)] == ["wallet"]
    assert fresh.deps.tickets.cut_off() == []


def test_a_ticket_opened_but_not_saved_still_carries_the_decision(chat_as, data, model, rows, backend_http, death,
                                                                  restart):
    """the ticket was open at the business while the paused case had no save past it: the decision found
    nothing waiting"""
    death.at = ("after", "openTicket")
    with pytest.raises(Killed):
        ring_claim(chat_as, data, model)
    (case,) = rows(f"select case_id, order_id from support.cases where case_id in ({MADE_IN_TESTS})")
    fresh = restart()
    fault = data.fault("fraud_ring", "false_claim")
    line = line_of(data, fault["order_id"], fault["claim"]["skus"][0])
    model.intakes[:] = [draft(issues=[issue("item_missing_or_wrong", order_id=case["order_id"],
                                            items=[words_of(line)])])]
    assert sweep(fresh) == {"carried_on": 1, "run_again": 1, "told": 0, "worked_again": 0}
    (only,) = rows(f"select ticket_id from support.tickets where case_id in ({MADE_IN_TESTS})")
    assert fresh.deps.tickets.waiting(case["case_id"])["ticket_id"] == only["ticket_id"]
    chat_id = fresh.deps.store.chat_of(case["case_id"])["conversation_id"]
    messages = fresh.deps.store.messages(chat_id)
    assert (messages[-1]["kind"], messages[-1]["text"]) == ("already_with_person", replies.STILL_WITH_PERSON)
    approve(backend_http, rows, case["case_id"], line)
    assert Relay(fresh.deps.tickets).poll_once() >= 1
    assert fresh.deps.store.messages(chat_id)[-1]["kind"] == "person_refunded"
    assert len(money(rows)) == 1


# a cancellation the dead run made is told as made, not as "nothing to cancel"


def cancellation(data, model):
    order = next(o for o in data.orders if o["status"] in ("PLACED", "CONFIRMED"))

    def queue() -> None:
        model.intakes[:] = [draft(issues=[issue("cancellation", order_id=order["order_id"])])]
    return order["customer_id"], order["order_id"], f"Please cancel my order {order['order_id']}", queue


def order_status(rows, order_id: str) -> str:
    return rows("select status from orders.orders where order_id = %s", order_id)[0]["status"]


def test_a_cancellation_cut_off_after_it_was_made_tells_the_customer_it_was_made(chat_as, data, model, rows, death,
                                                                                 restart, leases_run_out):
    """the run again found the order cancelled by the dead run itself and said there was nothing to cancel"""
    customer, order_id, text, queue = cancellation(data, model)
    chat = chat_as(customer)
    queue()
    cut_off(chat, death, ("after", "cancelOrder"), text)
    fresh = restart()
    leases_run_out()
    queue()
    assert sweep(fresh) == {"carried_on": 0, "run_again": 1, "told": 0, "worked_again": 0}
    said = chat.stored()[-1]
    (refund,) = money(rows)
    assert (said["kind"], refund["destination"]) == ("cancelled", "source")
    assert said["text"] == replies.cancelled(order_id, {"amount_paise": refund["amount_paise"],
                                                        "expected_settlement": "3-5 business days"})
    assert order_status(rows, order_id) == "CANCELLED"
    assert [c["state"] for c in rows(f"select state from support.cases where case_id in ({MADE_IN_TESTS})")] == [
        "RESOLVED"]


def test_a_cancellation_cut_off_before_it_was_made_and_cancelled_elsewhere_has_nothing_to_cancel(
        chat_as, data, model, rows, death, restart, leases_run_out, test_db_name):
    """the case's key was never used: the business refuses the cancel, and nothing is done"""
    customer, order_id, text, queue = cancellation(data, model)
    chat = chat_as(customer)
    queue()
    cut_off(chat, death, ("after", "moveCase:ACTIONING"), text)
    with db.connect("admin", dbname=test_db_name) as conn:
        conn.execute("update orders.orders set status = 'CANCELLED', cancelled_at = (select now from public.sim_clock) "
                     "where order_id = %s", (order_id,))
    fresh = restart()
    leases_run_out()
    queue()
    assert sweep(fresh) == {"carried_on": 0, "run_again": 1, "told": 0, "worked_again": 0}
    said = chat.stored()[-1]
    assert (said["kind"], said["text"]) == ("nothing_owed", replies.nothing_to_cancel(order_id, "order_cancelled"))
    assert money(rows) == []
    assert [c["state"] for c in rows(f"select state from support.cases where case_id in ({MADE_IN_TESTS})")] == [
        "RESOLVED"]


# a case with a person always gets its ticket: the hand-over is saved before the case moves


def safety(chat_as, data, model):
    model.intakes.append(draft(scope="safety", sentiment="negative", urgency="high"))
    chat_as(data.orders[0]["customer_id"]).say("The delivery partner threatened to hit me")


WITH_A_PERSON = {"ring claim": (ring_claim, "AWAITING_HUMAN"), "safety": (safety, "ESCALATED")}


@pytest.mark.parametrize("which", list(WITH_A_PERSON))
def test_a_case_cut_off_with_a_person_before_its_ticket_gets_it_from_the_sweep(which, chat_as, data, model, rows,
                                                                               death, restart, leases_run_out):
    say, person_state = WITH_A_PERSON[which]
    death.at = ("after", f"moveCase:{person_state}")
    with pytest.raises(Killed):
        say(chat_as, data, model)
    (case,) = rows(f"select case_id, state from support.cases where case_id in ({MADE_IN_TESTS})")
    assert case["state"] == person_state
    assert rows(f"select 1 from support.tickets where case_id in ({MADE_IN_TESTS})") == []
    fresh = restart()
    leases_run_out()
    calls = len(model.calls)
    model.intakes.clear()
    say_again = draft(scope="safety", sentiment="negative", urgency="high") if which == "safety" else None
    if say_again is None:
        fault = data.fault("fraud_ring", "false_claim")
        line = line_of(data, fault["order_id"], fault["claim"]["skus"][0])
        say_again = draft(issues=[issue("item_missing_or_wrong", order_id=fault["order_id"], items=[words_of(line)])])
    model.intakes.append(say_again)
    assert sweep(fresh) == {"carried_on": 1, "run_again": 1, "told": 0, "worked_again": 0}
    (only,) = rows(f"select ticket_id, status from support.tickets where case_id in ({MADE_IN_TESTS})")
    assert only["status"] == "OPEN"
    assert fresh.deps.tickets.waiting(case["case_id"])["ticket_id"] == only["ticket_id"]
    asked = [c["kind"] for c in model.calls[calls:]]
    assert asked.count("summary") == (which == "ring claim")  # the summary is written once, by the sweep
    assert sweep(fresh) == {"carried_on": 0, "run_again": 0, "told": 0, "worked_again": 0}


def test_a_ticket_that_would_not_open_is_opened_by_the_sweep(chat_as, data, model, rows, service, monkeypatch):
    opened = escalation.open_ticket

    def refused(*args, **kwargs):
        raise BackendError("the business did not answer")
    monkeypatch.setattr(escalation, "open_ticket", refused)
    chat, done, _, _ = ring_claim(chat_as, data, model)
    case_id = done["message"]["case_id"]
    assert chat.stored()[-1]["meta"]["no_ticket"] == [case_id]
    assert sweep(service) == {"carried_on": 0, "run_again": 0, "told": 0, "worked_again": 0}  # the business still refuses: tried again later
    monkeypatch.setattr(escalation, "open_ticket", opened)
    assert "summary" not in {c["kind"] for c in model.calls}  # no ticket yet, so no words for it
    assert service.deps.tickets.cut_off() == [case_id]
    assert sweep(service) == {"carried_on": 1, "run_again": 0, "told": 0, "worked_again": 0}
    assert [c["kind"] for c in model.calls][-2:] == ["summary", "risk_note"]  # asked once, when it was open
    assert ticket_of(rows, case_id)["status"] == "OPEN"
    assert service.deps.tickets.waiting(case_id)["ticket_id"] == ticket_of(rows, case_id)["ticket_id"]
    assert sweep(service) == {"carried_on": 0, "run_again": 0, "told": 0, "worked_again": 0}


def test_a_ticket_that_would_not_open_for_a_day_is_left(chat_as, data, model, rows, service, monkeypatch):
    def refused(*args, **kwargs):
        raise BackendError("the business did not answer")
    monkeypatch.setattr(escalation, "open_ticket", refused)
    ring_claim(chat_as, data, model)
    assert len(service.deps.tickets.cut_off()) == 1
    monkeypatch.setattr(ticket_graph, "OPEN_FOR", timedelta(0))
    assert service.deps.tickets.cut_off() == []


def test_a_decision_that_could_not_be_carried_out_is_tried_again_for_a_week(chat_as, data, model, rows, service,
                                                                            backend_http, monkeypatch):
    chat, done, _, _ = ring_claim(chat_as, data, model)
    case_id = done["message"]["case_id"]
    seen, keep = chat.stored()[-1]["seq"], ticket_graph.action_gateway.keep_outcome

    def broken(*args, **kwargs):
        raise RuntimeError("broken")
    monkeypatch.setattr(ticket_graph.action_gateway, "keep_outcome", broken)
    decide(backend_http, ticket_of(rows, case_id)["ticket_id"], {"decision": "reject",
                                                                 "reason": "records_show_it_arrived"})
    with pytest.raises(RuntimeError):
        Relay(service.deps.tickets).poll_once()
    assert service.deps.tickets.cut_off() == [case_id]
    assert sweep(service)["carried_on"] == 0  # still broken: tried again later
    with monkeypatch.context() as m:
        m.setattr(ticket_graph, "CARRY_FOR", timedelta(0))
        assert service.deps.tickets.cut_off() == []
    monkeypatch.setattr(ticket_graph.action_gateway, "keep_outcome", keep)
    assert sweep(service)["carried_on"] == 1
    assert [m["kind"] for m in later(chat, seen)] == ["person_rejected"]
    assert service.deps.tickets.cut_off() == []


def test_the_running_service_sweeps_by_itself(chat_as, data, model, death, restart, leases_run_out):
    customer, text, queue = missing_item(data, model)
    chat = chat_as(customer)
    queue()
    cut_off(chat, death, ("after", "moveCase:ACTIONING"), text)
    fresh = restart()
    leases_run_out()
    queue()
    with TestClient(create_app(fresh, sweep=Sweep(fresh, interval_s=0.05, older_than=timedelta(0)))):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and len(chat.stored()) < 3:
            time.sleep(0.05)
    assert kinds(chat) == [("customer", "message"), ("assistant", "refunded")]
