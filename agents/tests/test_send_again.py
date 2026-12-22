"""an action the business did not confirm: the sweep sends it again under the same key and tells the customer
("auto-retry later"; s27)."""

from datetime import timedelta

import httpx
import pytest

from hivemind_agents import backend_client, replies
from hivemind_agents.capabilities import action_gateway
from hivemind_agents.case_store import CaseStore
from hivemind_agents.store import ChatStore
from hivemind_agents.sweep import Sweep
from hivemind_backend import db
from scripted import NO_EXTRA_CHECKS, careful_sheet, draft, issue
from test_decisions import LosesAnswers, claim_item, fault_of, records_of, refunds_of
from test_sweep import (Killed, cancellation, death, leases_run_out, missing_item, order_status,  # noqa: F401
                        restart)

pytestmark = [pytest.mark.db]


def sweep(service) -> dict:
    return Sweep(service, older_than=timedelta(0)).sweep_once()


def kept(rows) -> list[dict]:
    return rows("select case_id, operation, tries, outcome, made is not null as made "
                "from agent.unconfirmed_actions order by created_at")


def pending_refund(chat_as, data, model, service, backend_http, before=True, lose=action_gateway.TRIES, n=0):
    """a double charge the rules refund alone; the business does not answer its tries (with before, it never got
    them; else the refund went through and the answers were lost). `lose`: tries lost from now on."""
    service.deps.http = LosesAnswers(backend_http, lose=lose, before=before)
    fault = fault_of(data, "duplicate_capture", n=n)
    chat, done = claim_item(chat_as, model, fault, None, f"Charged twice for {fault['order_id']}",
                            case_type="payment_failed")
    assert (done["message"]["kind"], done["case_state"]) == ("pending_system", "PENDING_SYSTEM"), done["message"]
    return chat, fault, done


def told_after(chat, seq: int) -> list[dict]:
    return [m for m in chat.stored() if m["seq"] > seq]


def state_of(rows, case_id: str) -> str:
    return rows("select state from support.cases where case_id = %s", case_id)[0]["state"]


def test_the_pending_reply_says_it_will_keep_trying(chat_as, data, model, service, backend_http, rows):
    chat, _, done = pending_refund(chat_as, data, model, service, backend_http)
    assert done["message"]["text"] == replies.PENDING_SYSTEM
    assert "I'll keep trying and tell you here" in replies.PENDING_SYSTEM
    ((row),) = kept(rows)
    assert (row["operation"], row["tries"], row["outcome"]) == ("refund", 0, None)
    (seq,) = rows("select message_seq from agent.unconfirmed_actions")
    (pending,) = [m for m in chat.stored() if m["seq"] == done["message"]["seq"]]
    assert seq["message_seq"] == pending["meta"]["reply_to"] == pending["seq"] - 1


@pytest.mark.parametrize("before", [True, False], ids=["never reached", "made, answers lost"])
def test_a_refund_not_confirmed_is_sent_again_and_told_once(before, chat_as, data, model, cases, rows, service,
                                                            backend_http):
    chat, fault, done = pending_refund(chat_as, data, model, service, backend_http, before=before)
    (case,) = cases()
    assert len(refunds_of(rows, case["case_id"])) == (0 if before else 1)
    assert sweep(service) == {"carried_on": 0, "run_again": 0, "told": 1, "worked_again": 0}
    (refund,) = refunds_of(rows, case["case_id"])
    (said,) = told_after(chat, done["message"]["seq"])
    assert said["kind"] == "refunded" and said["case_id"] == case["case_id"]
    assert said["text"].startswith("Our system has now confirmed it. A refund of " + replies.rupees(
        refund["amount_paise"]))
    assert said["meta"]["action"]["refund_id"] == refund["refund_id"]
    assert state_of(rows, case["case_id"]) == "RESOLVED"
    assert len(records_of(rows, case["case_id"])) == 1
    assert [(r["tries"], r["outcome"]) for r in kept(rows)] == [(1, "told")]
    assert sweep(service) == {"carried_on": 0, "run_again": 0, "told": 0, "worked_again": 0}
    assert len(told_after(chat, done["message"]["seq"])) == 1


def test_a_cancellation_made_whose_answers_were_lost_is_told_as_made(chat_as, data, model, rows, service,
                                                                      backend_http, cases):
    customer, order_id, text, queue = cancellation(data, model)
    service.deps.http = LosesAnswers(backend_http, lose=action_gateway.TRIES, path="/v1/actions/cancellations")
    chat = chat_as(customer)
    queue()
    done = chat.say(text)
    assert (done["message"]["kind"], done["case_state"]) == ("pending_system", "PENDING_SYSTEM")
    assert order_status(rows, order_id) == "CANCELLED"
    assert sweep(service)["told"] == 1
    (case,) = cases()
    (refund,) = refunds_of(rows, case["case_id"])
    (said,) = told_after(chat, done["message"]["seq"])
    assert (said["kind"], said["text"]) == ("cancelled", replies.confirmed(replies.cancelled(order_id, {
        "amount_paise": refund["amount_paise"], "expected_settlement": "3-5 business days"})))
    assert state_of(rows, case["case_id"]) == "RESOLVED"


def test_while_the_business_does_not_answer_the_case_waits_and_is_tried_each_sweep(chat_as, data, model, cases,
                                                                                    rows, service, backend_http):
    chat, _, done = pending_refund(chat_as, data, model, service, backend_http, lose=action_gateway.TRIES + 3)
    (case,) = cases()
    for tries in (1, 2, 3):
        assert sweep(service)["told"] == 0
        assert state_of(rows, case["case_id"]) == "PENDING_SYSTEM"
        assert [(r["tries"], r["outcome"]) for r in kept(rows)] == [(tries, None)]
    assert refunds_of(rows, case["case_id"]) == [] and told_after(chat, done["message"]["seq"]) == []
    assert sweep(service)["told"] == 1
    assert len(refunds_of(rows, case["case_id"])) == 1


def test_a_sweep_stops_at_the_first_action_with_no_answer(chat_as, data, model, rows, service, backend_http):
    pending_refund(chat_as, data, model, service, backend_http, lose=action_gateway.TRIES * 2 + 1)
    pending_refund(chat_as, data, model, service, backend_http, lose=action_gateway.TRIES + 1, n=1)
    service.deps.http.lose = 99
    assert sweep(service)["told"] == 0
    assert [r["tries"] for r in kept(rows)] == [1, 0]
    service.deps.http.lose = 0
    assert sweep(service)["told"] == 2
    assert [r["outcome"] for r in kept(rows)] == ["told", "told"]


def test_a_customer_who_writes_first_takes_the_action_over(chat_as, data, model, cases, rows, service, backend_http):
    chat, fault, done = pending_refund(chat_as, data, model, service, backend_http)
    model.intakes.append(draft(issues=[issue("payment_failed", order_id=fault["order_id"])]))
    model.intakes.append(NO_EXTRA_CHECKS)
    model.reconciles.append(careful_sheet)
    again = chat.say("any update on my double charge?")
    assert (again["message"]["kind"], again["case_state"]) == ("refunded", "RESOLVED"), again["message"]
    assert sweep(service)["told"] == 0
    assert [r["outcome"] for r in kept(rows)] == ["taken_over"]
    (case,) = cases()
    assert len(refunds_of(rows, case["case_id"])) == 1
    assert [m["kind"] for m in told_after(chat, done["message"]["seq"])] == ["message", "refunded"]


def test_two_pending_replies_on_one_case_are_told_once(chat_as, data, model, cases, rows, service, backend_http):
    chat, fault, done = pending_refund(chat_as, data, model, service, backend_http)
    service.deps.http.lose = action_gateway.TRIES
    model.intakes.append(draft(issues=[issue("payment_failed", order_id=fault["order_id"])]))
    model.intakes.append(NO_EXTRA_CHECKS)
    model.reconciles.append(careful_sheet)
    again = chat.say("any update on my double charge?")
    assert (again["message"]["kind"], again["case_state"]) == ("pending_system", "PENDING_SYSTEM")
    assert len(kept(rows)) == 1
    assert sweep(service)["told"] == 1
    assert [m["kind"] for m in told_after(chat, again["message"]["seq"])] == ["refunded"]
    (case,) = cases()
    assert len(refunds_of(rows, case["case_id"])) == 1


# refused on the try again (the records changed meanwhile): the case is worked again at once, as a button press for
# it would, and the rules decide on the records as they are now

CHANGED_MEANWHILE = {
    "packing": ("PACKING", "waiting_for_person", "AWAITING_HUMAN",
                lambda order_id: replies.cannot_cancel(order_id)),
    "cancelled elsewhere": ("CANCELLED", "nothing_owed", "RESOLVED",
                            lambda order_id: replies.nothing_to_cancel(order_id, "order_cancelled")),
    "delivered": ("DELIVERED", "nothing_owed", "RESOLVED",
                  lambda order_id: replies.nothing_to_cancel(order_id, "order_delivered")),
}


@pytest.mark.parametrize("meanwhile", list(CHANGED_MEANWHILE))
def test_a_cancel_refused_on_the_try_again_is_worked_again_at_once(meanwhile, chat_as, data, model, cases, rows,
                                                                  service, backend_http, test_db_name):
    status, kind, state, words = CHANGED_MEANWHILE[meanwhile]
    customer, order_id, text, queue = cancellation(data, model)
    service.deps.http = LosesAnswers(backend_http, lose=action_gateway.TRIES, before=True,
                                     path="/v1/actions/cancellations")
    chat = chat_as(customer)
    queue()
    done = chat.say(text)
    assert (done["message"]["kind"], done["case_state"]) == ("pending_system", "PENDING_SYSTEM")
    was = order_status(rows, order_id)
    with db.connect("admin", dbname=test_db_name) as conn:
        conn.execute("update orders.orders set status = %s where order_id = %s", (status, order_id))
    try:
        assert sweep(service) == {"carried_on": 0, "run_again": 0, "told": 0, "worked_again": 1}
        (case,) = cases()
        (said,) = told_after(chat, done["message"]["seq"])
        assert (said["kind"], said["text"]) == (kind, words(order_id))
        assert said["meta"]["reply_to"] == done["message"]["seq"] - 1  # the customer's message, answered again
        assert said["meta"]["llm_calls"] == (1 if state == "AWAITING_HUMAN" else 0)  # the ticket's summary
        assert state_of(rows, case["case_id"]) == state
        assert len(rows("select 1 from support.tickets where case_id = %s", case["case_id"])) == (
            1 if state == "AWAITING_HUMAN" else 0)
        assert order_status(rows, order_id) == status and refunds_of(rows, case["case_id"]) == []
        assert [r["outcome"] for r in kept(rows)] == ["refused"]
        assert sweep(service)["worked_again"] == 0
    finally:  # the other tests pick this order to cancel
        with db.connect("admin", dbname=test_db_name) as conn:
            conn.execute("update orders.orders set status = %s where order_id = %s", (was, order_id))


def test_a_refund_paid_elsewhere_meanwhile_is_told_as_already_refunded(chat_as, data, model, cases, rows, service,
                                                                       backend_http, test_db_name):
    chat, fault, done = pending_refund(chat_as, data, model, service, backend_http)
    (row,) = rows("select body from agent.unconfirmed_actions")
    parts = row["body"]["parts"]
    with db.connect("admin", dbname=test_db_name) as conn:  # a refund made another way: undone after the test
        conn.execute("insert into refunds_wallet.refunds (refund_id, order_id, amount_paise, destination, status, "
                     "reason, created_at, customer_id, route, idempotency_key) values ('RF-ELSEWHERE01', %s, %s, "
                     "'source', 'INITIATED', 'payment_error', (select now from public.sim_clock), %s, 'auto', "
                     "'elsewhere:1')", (fault["order_id"], sum(p["amount_paise"] for p in parts),
                                        fault["customer_id"]))
        for p in parts:
            conn.execute("insert into refunds_wallet.refund_parts (refund_id, order_id, part, amount_paise, basis) "
                         "values ('RF-ELSEWHERE01', %s, %s, %s, 'payment_error')",
                         (fault["order_id"], p["part"], p["amount_paise"]))
    model.intakes.append(NO_EXTRA_CHECKS)
    model.reconciles.append(careful_sheet)
    assert sweep(service)["worked_again"] == 1
    (case,) = cases()
    (said,) = told_after(chat, done["message"]["seq"])
    assert said["kind"] == "already_refunded", said["text"]
    assert state_of(rows, case["case_id"]) == "RESOLVED" and refunds_of(rows, case["case_id"]) == []


@pytest.mark.parametrize("at", [("after", "moveCase:ACTIONING"), ("after", "refundToSource"),
                                ("after", "moveCase:RESOLVED")], ids=["moved", "paid", "resolved"])
def test_a_sweep_cut_off_while_sending_again_is_finished_by_the_next_one(at, chat_as, data, model, cases, rows,
                                                                         service, backend_http, death, restart,
                                                                         leases_run_out):
    chat, _, done = pending_refund(chat_as, data, model, service, backend_http)
    death.at = at
    with pytest.raises(Killed):
        sweep(service)
    fresh = restart()
    assert sweep(fresh)["told"] == 0  # the dead sweep's lease still holds
    leases_run_out()
    assert sweep(fresh)["told"] == 1
    (case,) = cases()
    assert len(refunds_of(rows, case["case_id"])) == 1
    assert [m["kind"] for m in told_after(chat, done["message"]["seq"])] == ["refunded"]
    assert state_of(rows, case["case_id"]) == "RESOLVED"
    assert sweep(fresh)["told"] == 0


def test_a_chat_working_now_is_left_for_the_next_sweep(chat_as, data, model, rows, service, backend_http):
    chat, _, _ = pending_refund(chat_as, data, model, service, backend_http)
    lock = service.lock_for(chat.conversation_id)
    with lock:
        assert sweep(service)["told"] == 0
    assert [r["tries"] for r in kept(rows)] == [0]
    assert sweep(service)["told"] == 1


def test_an_action_kept_a_day_ago_is_left(chat_as, data, model, rows, service, backend_http, test_db_name):
    pending_refund(chat_as, data, model, service, backend_http)
    with db.connect("admin", dbname=test_db_name) as conn:
        conn.execute("update agent.unconfirmed_actions set created_at = now() - interval '25 hours'")
    assert sweep(service)["told"] == 0
    assert [r["tries"] for r in kept(rows)] == [0]


def test_the_update_keeps_a_question_still_waiting(chat_as, data, service, rows):
    """a reply that ended with a question: the customer's answer to it is still read as one after the update"""
    chat = chat_as(data.orders[0]["customer_id"])
    store: ChatStore = service.deps.store
    pending = {"asks": "order", "case_type": "refund", "queue": []}
    store.add_message(chat.conversation_id, "assistant", "which order?", "several", meta={"pending": pending})
    cases = CaseStore(store.conninfo)
    lease = cases.acquire("CASE-000000000000")
    cases.keep_unconfirmed(lease, chat.conversation_id, None,
                           {"operation": "refund", "key": "CASE-000000000000:remedy:1", "body": {}})
    cases.close()
    told = store.tell_confirmed(chat.conversation_id, "CASE-000000000000", "done", "refunded", {"sent_again": True})
    assert told["meta"]["pending"] == pending
    assert store.last_assistant_meta(chat.conversation_id)["pending"] == pending
    assert [r["outcome"] for r in kept(rows)] == ["told"]


# the business goes down after acting: the case cannot be moved on, so the run keeps the action itself


class GoesDown:
    """the backend, until the business goes down, once, at the first call `at` matches (with after, once that call
    went through): from then on no call gets an answer, until `up()`."""

    def __init__(self, inner, at, after: bool = False):
        self.inner, self.at, self.after = inner, at, after
        self.down = self.went_down = False

    def request(self, method, url, **kwargs):
        if not self.went_down and self.at(url, kwargs.get("json") or {}):
            self.down = self.went_down = True
            if self.after:
                return self.inner.request(method, url, **kwargs)
        if self.down:
            raise httpx.ConnectError("the business is down")
        return self.inner.request(method, url, **kwargs)

    def up(self) -> None:
        self.down = False


ACTION_PATH = {"refund": "/v1/actions/refunds", "cancel": "/v1/actions/cancellations"}


def at_action(name: str):
    return lambda url, body: url == ACTION_PATH[name]


def down_after_acting(name, after, chat_as, data, model, service, backend_http, monkeypatch):
    """the refund or cancel of a case the rules settle alone, with the business going down at its call (with
    after: right after it, so the move after it fails). (chat, text, queue, order, the first reply)"""
    monkeypatch.setattr(backend_client, "WAITS", (0.0, 0.0))
    monkeypatch.setattr(action_gateway, "WAITS", (0.0, 0.0))
    if name == "refund":
        customer, text, queue = missing_item(data, model)
        order_id = None
    else:
        customer, order_id, text, queue = cancellation(data, model)
    service.deps.http = GoesDown(backend_http, at_action(name), after=after)
    chat = chat_as(customer)
    queue()
    done = chat.say(text)
    return chat, text, queue, order_id, done


@pytest.mark.parametrize("after", [False, True], ids=["down at the action", "down right after it"])
@pytest.mark.parametrize("name", ["refund", "cancel"])
def test_the_business_down_after_acting_keeps_the_action_and_the_sweep_tells_once(
        name, after, chat_as, data, model, cases, rows, service, backend_http, monkeypatch):
    chat, _, _, order_id, done = down_after_acting(name, after, chat_as, data, model, service, backend_http,
                                                   monkeypatch)
    assert (done["message"]["kind"], done["message"]["text"]) == ("pending_system", replies.PENDING_SYSTEM)
    assert chat.streamed_text() in ("", replies.PENDING_SYSTEM)  # a refund already written is replaced
    (case,) = cases()
    assert state_of(rows, case["case_id"]) == "ACTIONING"
    assert [(r["operation"], r["tries"], r["made"], r["outcome"]) for r in kept(rows)] == [(name, 0, after, None)]
    assert len(refunds_of(rows, case["case_id"])) == (1 if after else 0)

    service.deps.http.up()
    assert sweep(service) == {"carried_on": 0, "run_again": 0, "told": 1, "worked_again": 0}
    (refund,) = refunds_of(rows, case["case_id"])
    (said,) = told_after(chat, done["message"]["seq"])
    assert said["kind"] == ("refunded" if name == "refund" else "cancelled")
    assert said["text"].startswith("Our system has now confirmed it. ")
    assert said["meta"]["action"]["decision_record_id"] and said["meta"]["sent_again"]
    assert state_of(rows, case["case_id"]) == "RESOLVED"
    assert len(records_of(rows, case["case_id"])) == 1
    if order_id:
        assert order_status(rows, order_id) == "CANCELLED"
    assert sweep(service)["told"] == 0
    assert len(told_after(chat, done["message"]["seq"])) == 1 and refunds_of(rows, case["case_id"]) == [refund]


def test_a_refund_written_before_the_business_went_down_is_replaced_on_the_screen(
        chat_as, data, model, service, backend_http, monkeypatch):
    chat, _, _, _, done = down_after_acting("refund", True, chat_as, data, model, service, backend_http, monkeypatch)
    assert any(e["type"] == "token" for e in chat.events)
    assert chat.streamed_text() == done["message"]["text"] == replies.PENDING_SYSTEM


def test_while_the_business_stays_down_the_kept_action_is_tried_each_sweep(chat_as, data, model, cases, rows,
                                                                            service, backend_http, monkeypatch):
    chat, _, _, _, done = down_after_acting("refund", False, chat_as, data, model, service, backend_http,
                                            monkeypatch)
    (case,) = cases()
    for tries in (1, 2):
        assert sweep(service)["told"] == 0
        assert state_of(rows, case["case_id"]) == "ACTIONING"
        assert [(r["tries"], r["outcome"]) for r in kept(rows)] == [(tries, None)]
    assert refunds_of(rows, case["case_id"]) == [] and told_after(chat, done["message"]["seq"]) == []
    service.deps.http.up()
    assert sweep(service)["told"] == 1
    assert len(refunds_of(rows, case["case_id"])) == 1 and state_of(rows, case["case_id"]) == "RESOLVED"


def test_a_message_while_the_business_is_still_down_leaves_the_action_to_the_sweep(
        chat_as, data, model, cases, rows, service, backend_http, monkeypatch):
    chat, text, queue, _, done = down_after_acting("cancel", True, chat_as, data, model, service, backend_http,
                                                   monkeypatch)
    queue()
    assert chat.say(text)["message"]["kind"] == "trouble"
    service.deps.http.up()
    assert sweep(service)["told"] == 1
    (case,) = cases()
    assert [m["kind"] for m in told_after(chat, done["message"]["seq"]) if m["role"] == "assistant"] == \
        ["trouble", "cancelled"]
    assert len(refunds_of(rows, case["case_id"])) == 1 and state_of(rows, case["case_id"]) == "RESOLVED"


@pytest.mark.parametrize("name", ["refund", "cancel"])
def test_a_message_once_the_business_is_back_finishes_the_case_and_the_sweep_leaves_it(
        name, chat_as, data, model, cases, rows, service, backend_http, monkeypatch):
    chat, text, queue, _, done = down_after_acting(name, False, chat_as, data, model, service, backend_http,
                                                   monkeypatch)
    service.deps.http.up()
    queue()
    again = chat.say(text)
    assert again["message"]["kind"] == ("refunded" if name == "refund" else "cancelled")
    assert again["case_state"] == "RESOLVED"
    assert sweep(service)["told"] == 0
    assert [r["outcome"] for r in kept(rows)] == ["taken_over"]
    (case,) = cases()
    assert len(refunds_of(rows, case["case_id"])) == 1
    assert [m["kind"] for m in told_after(chat, done["message"]["seq"]) if m["role"] == "assistant"] == \
        [again["message"]["kind"]]


def test_the_business_down_before_anything_was_sent_keeps_nothing(chat_as, data, model, cases, rows, service,
                                                                 backend_http, monkeypatch):
    monkeypatch.setattr(backend_client, "WAITS", (0.0, 0.0))
    customer, text, queue = missing_item(data, model)
    service.deps.http = GoesDown(backend_http, lambda url, body: body.get("state") == "ACTIONING")
    chat = chat_as(customer)
    queue()
    assert chat.say(text)["message"]["kind"] == "trouble"
    assert kept(rows) == []
    (case,) = cases()
    assert refunds_of(rows, case["case_id"]) == []
