"""a person in customer care asks the customer something. until it is answered their ticket cannot be decided, so the
question must never be lost: not behind another question, not when the customer comes back in a new chat. and what the
customer sends with the answer, or about a case a person has, reaches that case."""

import pytest

from hivemind_agents import replies
from hivemind_agents.relay import Relay
from scripted import NO_EXTRA_CHECKS, careful_sheet, draft, issue
from test_tickets_in_the_graph import case_state, decide, ring_claim, ticket_of

pytestmark = pytest.mark.db

MISSING = "item_missing_or_wrong"
SEALED = "Was the outer bag sealed when it came?"
DOOR = "Was the order left at the door?"


@pytest.fixture
def asks(rows, service, backend_http):
    """the person who has the case asks the customer, or decides"""
    def ask(case_id: str, question: str | None = None, **decision) -> str:
        ticket_id = ticket_of(rows, case_id)["ticket_id"]
        decide(backend_http, ticket_id, decision or {"decision": "ask", "question": question})
        Relay(service.deps.tickets).poll_once()
        return ticket_id
    return ask


@pytest.fixture
def events(rows):
    def of(ticket_id: str, type_: str) -> list[dict]:
        return [r["payload"] for r in rows("select payload from support.ticket_events where ticket_id = %s and "
                                           "type = %s order by seq", ticket_id, type_)]
    return of


def words_for(data, order_id: str) -> str:
    line = next(x for x in data.t["orders.order_lines"] if x["order_id"] == order_id)
    return line["name"].split("(")[0].split(" ", 1)[1].lower()


def claims(model, order_id: str, *items) -> None:
    model.intakes[:] = [draft(issues=[issue(MISSING, order_id=order_id, items=list(items))], sentiment="negative"),
                        NO_EXTRA_CHECKS]
    model.reconciles[:] = [careful_sheet] * 4


def second_order(data, fault) -> str:
    return next(o["order_id"] for o in data.by_customer[fault["customer_id"]]
                if o["order_id"] != fault["order_id"] and o["status"] == "DELIVERED")


def test_our_own_question_comes_again_after_the_persons_is_answered(chat_as, data, model, rows, asks, events):
    chat, done, fault, _ = ring_claim(chat_as, data, model)
    case_id, second = done["message"]["case_id"], second_order(data, fault)
    claims(model, second)
    ours = chat.say(f"Something was missing in {second} too.")["message"]
    assert ours["kind"] == "ask_items"
    ticket_id = asks(case_id, SEALED)
    assert chat.stored()[-1]["text"] == replies.question_from_person(SEALED)
    answered = chat.say("Yes it was sealed")["message"]
    assert events(ticket_id, "customer_answer") == [{"text": "Yes it was sealed"}]
    assert answered["text"].startswith(replies.ANSWER_PASSED_ON) and answered["text"].endswith(ours["text"])
    assert answered["chips"] == ours["chips"]
    claims(model, second)
    model.intakes[:] = [NO_EXTRA_CHECKS]
    chat.say(ours["chips"][0]["text"])
    assert rows("select 1 from support.cases where order_id = %s and issue_type = %s", second, MISSING)


def test_two_people_who_ask_both_get_their_answer(chat_as, data, model, rows, asks, events):
    chat, done, fault, _ = ring_claim(chat_as, data, model)
    first, second = done["message"]["case_id"], second_order(data, fault)
    claims(model, second, words_for(data, second))
    other = chat.say(f"The {words_for(data, second)} did not come in {second}.")["message"]["case_id"]
    assert case_state(rows, other) == "AWAITING_HUMAN"
    one, two = asks(first, SEALED), asks(other, DOOR)
    again = chat.say("No, it was handed to me")["message"]
    assert again["text"].endswith(replies.question_from_person(SEALED))
    assert chat.say("Yes, sealed")["message"]["text"] == replies.ANSWER_PASSED_ON
    assert events(two, "customer_answer") == [{"text": "No, it was handed to me"}]
    assert events(one, "customer_answer") == [{"text": "Yes, sealed"}]
    assert {case_state(rows, c) for c in (first, other)} == {"AWAITING_HUMAN"}
    assert {ticket_of(rows, c)["status"] for c in (first, other)} == {"OPEN"}


def test_the_question_follows_the_customer_to_a_new_chat(chat_as, data, model, rows, asks, events):
    old, done, fault, line = ring_claim(chat_as, data, model)
    case_id, words = done["message"]["case_id"], words_for(data, fault["order_id"])
    ticket_id = asks(case_id, SEALED)
    new = chat_as(fault["customer_id"])
    claims(model, fault["order_id"], words)
    reply = new.say(f"Any news about the {words} in {fault['order_id']}?")["message"]
    assert reply["case_id"] == case_id and replies.question_from_person(SEALED) in reply["text"]
    assert case_state(rows, case_id) == "AWAITING_CUSTOMER"
    assert [e["text"] for e in events(ticket_id, "customer_followup")] == [
        f"Any news about the {words} in {fault['order_id']}?"]
    calls = len(model.calls)
    assert new.say("Yes, it was sealed")["message"]["text"] == replies.ANSWER_PASSED_ON
    assert len(model.calls) == calls and events(ticket_id, "customer_answer") == [{"text": "Yes, it was sealed"}]
    assert (case_state(rows, case_id), ticket_of(rows, case_id)["status"]) == ("AWAITING_HUMAN", "OPEN")
    before = len(old.stored())
    asks(case_id, decision="reject", reason="cannot_be_confirmed")
    assert new.stored()[-1]["kind"] == "person_rejected" and len(old.stored()) == before


def test_with_a_second_problem_in_the_message_both_questions_are_asked_in_turn(chat_as, data, model, rows, asks,
                                                                              events):
    _, done, fault, _ = ring_claim(chat_as, data, model)
    case_id, second = done["message"]["case_id"], second_order(data, fault)
    words = words_for(data, fault["order_id"])
    ticket_id = asks(case_id, SEALED)
    new = chat_as(fault["customer_id"])
    model.intakes[:] = [draft(issues=[issue(MISSING, order_id=second),
                                      issue(MISSING, order_id=fault["order_id"], items=[words])])]
    reply = new.say(f"Something was missing in {second}, and the {words} in {fault['order_id']}.")["message"]
    assert reply["text"].endswith(replies.question_from_person(SEALED)) and reply["chips"] == []
    reply = new.say("Yes, sealed")["message"]
    assert events(ticket_id, "customer_answer") == [{"text": "Yes, sealed"}]
    assert reply["text"].endswith(replies.which_item(MISSING, second)) and reply["chips"]


def test_a_message_in_the_old_chat_after_its_case_was_settled_is_read_as_any_other(chat_as, data, model, rows, asks):
    old, done, fault, _ = ring_claim(chat_as, data, model)
    case_id, words = done["message"]["case_id"], words_for(data, fault["order_id"])
    asks(case_id, SEALED)
    new = chat_as(fault["customer_id"])
    claims(model, fault["order_id"], words)
    new.say(f"Any news about the {words} in {fault['order_id']}?")
    new.say("Yes, it was sealed")
    asks(case_id, decision="reject", reason="cannot_be_confirmed")
    assert case_state(rows, case_id) == "RESOLVED"
    assert old.say("hello")["message"]["kind"] == "greeting"
    assert old.say("thanks")["message"]["kind"] == "thanks"


@pytest.mark.parametrize("when", ["with the answer", "on its own"])
def test_a_photo_reaches_the_case_a_person_has(when, chat_as, data, model, rows, asks, events):
    chat, done, fault, _ = ring_claim(chat_as, data, model)
    case_id = done["message"]["case_id"]
    photo = chat.send_photo(data.photo(data.fault("damaged_item", "store_damage")))
    if when == "with the answer":
        ticket_id = asks(case_id, "Could you send a photo of the bag?")
        chat.say("Here it is.", photos=[photo])
        (event,) = events(ticket_id, "customer_answer")
    else:
        ticket_id = ticket_of(rows, case_id)["ticket_id"]
        model.intakes[:] = [draft(issues=[issue(MISSING, about="P1", wants="adds")])]
        chat.say("Here is what the bag looked like.", photos=[photo])
        (event,) = events(ticket_id, "customer_followup")
    (kept,) = rows("select case_id from support.attachments where attachment_id = %s", photo)
    assert kept["case_id"] == case_id and event["text"].endswith("(1 photo sent with this)")


def test_a_safety_message_does_not_lose_the_open_question(chat_as, data, model, rows):
    fault = data.fault("missing_item", "store_miss")
    chat = chat_as(fault["customer_id"])
    claims(model, fault["order_id"])
    ours = chat.say(f"Something did not come in {fault['order_id']}.")["message"]
    model.intakes[:] = [draft(scope="safety")]
    safety = chat.say("And the rider pushed me, I am hurt.")["message"]
    assert safety["text"] == replies.SAFETY and safety["chips"] == []  # no question under a safety reply
    assert chat.say("ok")["message"]["text"].endswith(ours["text"])
    model.intakes[:], model.reconciles[:] = [NO_EXTRA_CHECKS], [careful_sheet] * 4
    chat.say(ours["chips"][0]["text"])
    assert rows("select 1 from support.cases where order_id = %s and issue_type = %s", fault["order_id"], MISSING)


def test_a_safety_message_in_a_new_chat_opens_the_ticket_a_question_waits_on(chat_as, data, model, rows, asks,
                                                                            events):
    customer = data.orders[0]["customer_id"]
    model.intakes[:] = [draft(scope="safety")]
    case_id = chat_as(customer).say("The rider threatened me.")["message"]["case_id"]
    ticket_id = asks(case_id, "Are you safe right now?")
    model.intakes[:] = [draft(scope="safety")]
    reply = chat_as(customer).say("The rider is outside my door again.")["message"]
    assert reply["case_id"] == case_id and reply["text"] == replies.STILL_WITH_PERSON
    assert events(ticket_id, "customer_answer") == [{"text": "The rider is outside my door again."}]
    assert (case_state(rows, case_id), ticket_of(rows, case_id)["status"]) == ("ESCALATED", "OPEN")
