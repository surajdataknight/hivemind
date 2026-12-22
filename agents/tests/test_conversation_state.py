"""what a chat is about, kept with each reply (conversation.py): what is stored, that a message run again after a
crash reads it as it was before that message, and that the messages hivemind writes later carry it on. how
follow-ups are answered is tested in evals/tests/test_follow_ups.py, attacks on it in test_l6_follow_ups.py."""

from uuid import uuid4

import pytest

from hivemind_agents import replies
from hivemind_agents.backend_client import BackendClient, BackendError
from hivemind_agents.contracts import ChatState, Problem
from scripted import NO_EXTRA_CHECKS, careful_sheet, draft, issue
from test_sweep import (cut_off, death, leases_run_out, line_of, missing_item, restart, sweep,  # noqa: F401
                        words_of)

pytestmark = pytest.mark.db

MISSING = "item_missing_or_wrong"


def state(chat) -> list[Problem]:
    return chat.service.deps.store.chat_state(chat.conversation_id).problems


def paid_claim(chat_as, data, model):
    """a chat whose first claim was refunded; (the chat, its fault, the words for another item of the order)"""
    customer, text, queue = missing_item(data, model)
    chat = chat_as(customer)
    queue()
    assert chat.say(text)["message"]["kind"] == "refunded"
    fault = data.fault("missing_item", "store_miss")
    sku = fault["facts"]["missing"][0]["sku"]
    other = next(x for x in data.t["orders.order_lines"] if x["order_id"] == fault["order_id"] and x["sku"] != sku)
    return chat, fault, words_of(other)


def read_as(model, *readings) -> None:
    model.intakes[:] = [draft(issues=readings, sentiment="negative"), NO_EXTRA_CHECKS]
    model.reconciles[:] = [careful_sheet] * 4


def test_the_state_kept_with_a_reply_is_codes_amounts_and_the_orders_own_names(chat_as, data, model):
    chat, fault, _ = paid_claim(chat_as, data, model)
    line = line_of(data, fault["order_id"], fault["facts"]["missing"][0]["sku"])
    (kept,) = state(chat)
    assert kept == Problem(case_type=MISSING, order_id=fault["order_id"], items=[line["name"]], stands="refunded",
                           case_id=chat.stored()[-1]["case_id"], amount_paise=fault["expected"]["owed_paise"],
                           paid_to="source", reason="proven")
    model.intakes[:] = [draft(scope="out_of_scope")]
    chat.say("Can you suggest a recipe?")
    assert state(chat) == [kept]  # a message about nothing in it leaves it as it is


FOLLOW_UPS = {
    "a dispute": lambda order, words: issue(MISSING, about="P1", wants="disagrees"),
    "another item": lambda order, words: issue(MISSING, about="P1", wants="adds", items=[words]),
}
CUT_OFF_AT = [("before", "llm"), ("after", "moveCase:REOPENED"), ("after", "openCase"),
              ("after", "moveCase:INVESTIGATING"), ("after", "moveCase:ACTIONING"), ("after", "refundToSource"),
              ("after", "creditWallet"), ("after", "moveCase:RESOLVED")]


@pytest.mark.parametrize("at", CUT_OFF_AT, ids=[" ".join(x) for x in CUT_OFF_AT])
@pytest.mark.parametrize("what", list(FOLLOW_UPS))
def test_a_follow_up_cut_off_is_run_again_about_the_same_problem_and_nothing_is_paid_twice(
        what, at, chat_as, data, model, rows, death, restart, leases_run_out):  # noqa: F811
    chat, fault, words = paid_claim(chat_as, data, model)
    before = state(chat)
    reading = FOLLOW_UPS[what](fault["order_id"], words)
    text = f"The {words} did not come either." if what == "another item" else "No, that is not right."
    read_as(model, reading)
    death.at = at
    try:
        chat.say(text)
    except BaseException as exc:  # noqa: BLE001
        assert type(exc).__name__ == "Killed"
    else:
        pytest.skip("this follow-up makes no such call")
    assert chat.stored()[-1]["role"] == "customer" and state(chat) == before
    fresh = restart()
    leases_run_out()
    read_as(model, reading)
    assert sweep(fresh)["run_again"] == 1
    reply = chat.stored()[-1]
    assert reply["role"] == "assistant" and reply["kind"] not in ("ask_order", "ask_items", "clarify", "trouble")
    assert {p.order_id for p in state(chat)} == {fault["order_id"]}
    paid = rows("select d.record -> 'proposal' -> 'parts' as parts from refunds_wallet.refunds r join "
                "support.decision_records d using (decision_record_id) where r.order_id = %s and "
                "r.idempotency_key is not null", fault["order_id"])
    parts = [x["part"] for p in paid for x in p["parts"]]
    assert len(parts) == len(set(parts)) and len(parts) in ((1,) if what == "a dispute" else (1, 2))


def test_a_question_asked_again_cut_off_after_its_case_opened_again_ends_resolved(
        chat_as, data, model, rows, death, restart, leases_run_out):  # noqa: F811
    fault = data.fault("delay", "store_delay")
    chat = chat_as(data.order(fault["order_id"])["customer_id"])
    chat.say(f"Where is my order {fault['order_id']}?")
    why = draft(issues=[issue("where_is_my_order", about="P1", wants="why")])
    model.intakes[:] = [why]
    cut_off(chat, death, ("after", "moveCase:REOPENED"), "Why was it late?")
    fresh = restart()
    leases_run_out()
    model.intakes[:] = [why]
    assert sweep(fresh)["run_again"] == 1
    (case,) = rows("select state from support.cases where order_id = %s and created_at >= "
                   "(select now from public.sim_clock)", fault["order_id"])
    assert case["state"] == "RESOLVED" and "held up at the store" in chat.stored()[-1]["text"]


def test_a_reply_about_trouble_on_our_side_keeps_the_question_and_what_the_chat_is_about(chat_as, data, model,
                                                                                        monkeypatch):
    chat, fault, _ = paid_claim(chat_as, data, model)
    second = next(o["order_id"] for o in data.by_customer[fault["customer_id"]]
                  if o["order_id"] != fault["order_id"] and o["status"] == "DELIVERED")
    model.intakes[:] = [draft(issues=[issue(MISSING, order_id=second)])]
    asked = chat.say(f"Something was missing in {second} too.")["message"]
    before = state(chat)
    with monkeypatch.context() as m:
        def down(self, limit=5):
            raise BackendError("listMyOrders: 503")
        m.setattr(BackendClient, "my_orders", down)
        trouble = chat.say(asked["chips"][0]["text"])["message"]
    assert trouble["kind"] == "trouble" and trouble["chips"] == asked["chips"] and state(chat) == before
    read_as(model)
    model.intakes[:] = [NO_EXTRA_CHECKS]  # the same answer again: read by code, the model is not asked
    assert chat.say(asked["chips"][0]["text"])["message"]["kind"] != "clarify"
    assert state(chat)[0].order_id == second


def test_with_two_chats_open_a_case_decided_in_the_other_reads_as_decided(service, data, chat_as):
    """before, "any update?" in the first chat still said the case was with a person, after the person had decided it
    and the decision was written in the newer chat"""
    store, customer = service.deps.store, data.orders[0]["customer_id"]
    first, newer = chat_as(customer).conversation_id, chat_as(customer).conversation_id
    decided = Problem(case_type=MISSING, order_id="ORD-100001", case_id="CASE-0000000000B1", stands="with_a_person",
                      ticket_id="TKT-0000000001")
    waiting = Problem(case_type="refund", order_id="ORD-100002", case_id="CASE-0000000000B2", stands="with_a_person")
    here = Problem(case_type="quality", order_id="ORD-100003", case_id="CASE-0000000000B3", stands="with_a_person")
    for chat, problems in ((first, [decided, waiting, here]), (newer, [decided, waiting])):
        store.add_message(chat, "assistant", "A specialist will look.", "waiting_for_person", meta={
            "state": ChatState(problems=problems).model_dump(mode="json", exclude_defaults=True)})
    for case_id, chat in ((decided.case_id, newer), (waiting.case_id, newer), (here.case_id, first)):
        store.link_case(case_id, chat)
    store.tell(newer, decided.case_id, "...", "person_approved", {"event_id": uuid4().hex},
               {"stands": "refunded", "amount_paise": 9500, "paid_to": "wallet", "reason": "person"})
    seen = {p.case_id: p for p in store.chat_state(first).problems}
    assert (seen[decided.case_id].stands, seen[decided.case_id].amount_paise) == ("refunded", 9500)
    assert seen[decided.case_id].paid_to == "wallet" and seen[decided.case_id].order_id == "ORD-100001"
    assert seen[waiting.case_id].stands == "with_a_person" and seen[here.case_id].stands == "with_a_person"
    assert [p.case_id for p in store.chat_state(first).problems] == [decided.case_id, waiting.case_id, here.case_id]


def test_a_message_written_later_keeps_the_open_question_and_says_how_the_case_stands(service, data, chat_as):
    store = service.deps.store
    chat = chat_as(data.orders[0]["customer_id"]).conversation_id
    case = Problem(case_type=MISSING, order_id="ORD-100001", case_id="CASE-0000000000A1", stands="with_a_person")
    other = Problem(case_type="refund", order_id="ORD-100002", case_id="CASE-0000000000A2", stands="pending")
    pending, chips = {"asks": "coupon_code", "case_type": "offers_coupons"}, [{"label": "x", "text": "x"}]
    store.add_message(chat, "assistant", "Which coupon?", "ask_coupon_code", meta={
        "pending": pending, "chips": chips,
        "state": ChatState(problems=[other, case]).model_dump(mode="json", exclude_defaults=True)})

    told = store.tell(chat, case.case_id, "...", "person_rejected", {"event_id": uuid4().hex},
                      {"stands": "refused_by_a_person", "reason": "cannot_be_confirmed"})
    assert (told["meta"]["pending"], told["meta"]["chips"]) == (pending, chips)
    assert [(p.case_id, p.stands) for p in store.chat_state(chat).problems] == [
        (case.case_id, "refused_by_a_person"), (other.case_id, "pending")]

    store.tell_confirmed(chat, other.case_id, replies.confirmed("done"), "refunded", {"sent_again": True},
                         {"stands": "refunded", "amount_paise": 100, "paid_to": "source"})
    assert [(p.case_id, p.stands) for p in store.chat_state(chat).problems] == [
        (other.case_id, "refunded"), (case.case_id, "refused_by_a_person")]
    assert store.last_assistant_meta(chat)["pending"] == pending

    question = {"asks": "info_for_person", "case_id": case.case_id, "question": "Was the bag sealed?"}
    for _ in range(2):  # asked again about the same case: the new question takes the first one's place
        asks = store.tell(chat, case.case_id, "...", "person_asks", {"pending": question}, {"stands": "with_a_person"})
        assert asks["meta"]["pending"] == {**question, "before": {"pending": pending, "chips": chips}}
        assert "chips" not in asks["meta"]  # ours are shown when it is asked again
    assert store.chat_state(chat, before=asks["seq"] - 1).problems[0].case_id == other.case_id  # before both
