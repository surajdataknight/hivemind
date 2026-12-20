"""a photo a customer sends never disappears without a word, whatever it came with: an item or a quality problem has it
looked at and is not asked for it again, a case that goes to a person keeps it, one sent before its problem is clear
waits for the next message, and with any other problem the customer is told it was not used."""

import pytest

from hivemind_agents import replies
from hivemind_agents.contracts import IntentHint
from scripted import NO_EXTRA_CHECKS, calls_of, careful_sheet, draft, issue, photo_reader
from test_tickets_in_the_graph import ticket_of

pytestmark = pytest.mark.db


@pytest.fixture
def fault(data):
    return data.fault("damaged_item", "transit_damage")


@pytest.fixture
def item(data, fault):
    return data.line(fault)["name"].split(" (")[0]


@pytest.fixture
def chat(chat_as, fault):
    return chat_as(fault["customer_id"])


@pytest.fixture
def photo(chat, data, fault):
    return chat.send_photo(data.photo(fault))


@pytest.fixture
def reads(model, test_db):
    """what the model reads the next message as; every check after it goes by the records"""
    model.photo_reader = photo_reader(test_db)

    def script(*drafts):
        model.intakes[:] = [*drafts, *[NO_EXTRA_CHECKS] * 3]
        model.reconciles[:] = [careful_sheet] * 4
    return script


@pytest.fixture
def case_of(rows):
    return lambda photo: rows("select case_id from support.attachments where attachment_id = %s", photo)[0]["case_id"]


def damaged(order_id, *items):
    return draft(issues=[issue("quality", order_id=order_id, items=items)], sentiment="negative")


def used(done, photo, model, case_of) -> bool:
    return (done["message"]["kind"] == "refunded" and case_of(photo) == done["message"]["case_id"]
            and len(calls_of(model, "photo")) == 1)


# it came with an answer, or before the words


def test_sent_with_the_answer_to_which_item(chat, photo, fault, item, reads, model, case_of):
    reads(damaged(fault["order_id"]))
    assert chat.say(f"Something in {fault['order_id']} came squashed.")["message"]["kind"] == "ask_items"
    reads()
    assert used(chat.say(item, photos=[photo]), photo, model, case_of)


def test_sent_with_the_answer_to_which_order(chat, photo, fault, item, reads, model, case_of):
    reads(damaged(None, item))
    assert chat.say(f"My {item} came squashed.")["message"]["kind"] == "ask_order"
    reads()
    assert used(chat.say(fault["order_id"], photos=[photo]), photo, model, case_of)


def test_sent_before_the_words(chat, photo, fault, item, reads, model, case_of):
    reads(draft(unclear=True))
    first = chat.say("Here is the photo.", photos=[photo])["message"]
    assert first["text"] == f"{replies.CLARIFY} {replies.photo_waits(1)}" and case_of(photo) is None
    assert chat.say("hello")["message"]["kind"] == "greeting"  # it still waits
    reads(damaged(fault["order_id"], item))
    assert used(chat.say(f"My {item} in {fault['order_id']} came squashed."), photo, model, case_of)


def test_sent_as_the_answer_itself(chat, photo, fault, item, reads, model, case_of):
    reads(damaged(fault["order_id"]))
    question = chat.say(f"Something in {fault['order_id']} came squashed.")["message"]
    reads(draft(issues=[issue("quality", about="P1")]))
    again = chat.say("This one.", photos=[photo])["message"]
    assert again["kind"] == "ask_again" and again["text"].startswith(replies.photo_waits(1))
    assert again["text"].endswith(question["text"]) and again["chips"] == question["chips"]
    reads()
    assert used(chat.press(question["chips"][[c["text"].split(" (")[0] for c in question["chips"]].index(item)]),
                photo, model, case_of)


def test_sent_when_hivemind_was_in_trouble(chat, photo, fault, item, reads, model, case_of):
    model.intakes[:] = [RuntimeError("400 bad request")] * 6
    first = chat.say(f"My {item} in {fault['order_id']} came squashed.", photos=[photo])["message"]
    assert (first["kind"], first["text"]) == ("trouble", f"{replies.TROUBLE} {replies.photo_waits(1)}")
    reads(damaged(fault["order_id"], item))
    assert used(chat.say(f"My {item} in {fault['order_id']} came squashed."), photo, model, case_of)


# it came with a problem no photo settles


@pytest.mark.parametrize("text, read", [
    ("where is my order", None),
    ("Cancel {order}", "cancellation"),
    ("My payment on {order} failed but the money is gone", "payment_failed"),
    ("FRESH50 did not work on {order}", "offers_coupons")])
def test_a_problem_settled_without_it_says_so_and_lets_it_go(text, read, chat, photo, fault, item, reads, model,
                                                             case_of):
    order = fault["order_id"]
    code = {"coupon_code": "FRESH50"} if read == "offers_coupons" else {}
    reads(*([draft(issues=[issue(read, order_id=order, **code)])] if read else []))
    done = chat.say(text.format(order=order), photos=[photo])["message"]
    assert done["text"].endswith(replies.PART_BREAK + replies.PHOTO_NOT_USED)
    assert chat.streamed_text() == done["text"]
    assert case_of(photo) is None and calls_of(model, "photo") == []
    reads(damaged(order, item))  # a picture of something else is not taken for the item's
    assert chat.say(f"My {item} in {order} came squashed.")["message"]["kind"] == "ask_photo"


def test_our_question_still_comes_last(chat, photo, fault, reads):
    reads(draft(issues=[issue("offers_coupons", order_id=fault["order_id"])]))
    done = chat.say(f"The coupon did not work on {fault['order_id']}.", photos=[photo])["message"]
    assert done["kind"] == "ask_coupon_code"
    assert done["text"] == replies.PHOTO_NOT_USED + replies.PART_BREAK + replies.which_coupon(fault["order_id"])


@pytest.mark.parametrize("read", ["delivery_partner_behaviour", "refund"])
def test_a_case_that_goes_to_a_person_keeps_it(read, chat, photo, fault, reads, rows, model, case_of):
    reads(draft(issues=[issue(read, order_id=fault["order_id"])]))
    words = f"Please look at {fault['order_id']}, this is not right."
    done = chat.say(words, photos=[photo])["message"]
    assert done["kind"] == "waiting_for_person" and case_of(photo) == done["case_id"]
    assert done["text"].endswith(replies.photo_on_case(1)) and calls_of(model, "photo") == []
    file = ticket_of(rows, done["case_id"])["handoff"]
    assert file["customer_words"] == f"{words} (1 photo sent with this)"


def test_the_item_problem_has_it_not_the_report_before_it(chat, photo, fault, item, reads, rows, model, case_of):
    order = fault["order_id"]
    reads(draft(issues=[issue("delivery_partner_behaviour", order_id=order),
                        issue("quality", order_id=order, items=[item])]))
    done = chat.say(f"The rider on {order} was rude and the {item} came squashed.", photos=[photo])["message"]
    (quality,) = rows("select case_id from support.cases where order_id = %s and issue_type = 'quality'", order)
    assert case_of(photo) == quality["case_id"] and len(calls_of(model, "photo")) == 1
    assert replies.photo_on_case(1) not in done["text"] and replies.PHOTO_NOT_USED not in done["text"]


def test_one_that_waits_is_let_go_by_the_next_problem(chat, photo, fault, item, reads):
    reads(draft(unclear=True))
    chat.say("Here is the photo.", photos=[photo])
    later = chat.say("where is my order")["message"]
    assert replies.PHOTO_NOT_USED not in later["text"]
    reads(damaged(fault["order_id"], item))
    assert chat.say(f"My {item} in {fault['order_id']} came squashed.")["message"]["kind"] == "ask_photo"


def test_a_case_worked_again_later_does_not_speak_of_it(chat, photo, fault, reads):
    reads(draft(issues=[issue("cancellation", order_id=fault["order_id"])]))
    chat.say(f"Cancel {fault['order_id']}", photos=[photo])
    seq = next(m["seq"] for m in chat.stored() if m["role"] == "customer")
    again = chat.service.work_case_again(chat.conversation_id, seq,
                                         IntentHint(case_type="cancellation", order_id=fault["order_id"]))
    assert replies.PHOTO_NOT_USED not in again["message"]["text"]


def test_a_photo_the_business_refuses_is_not_kept_waiting(chat_as, chat, data, fault, item, reads, case_of):
    other = chat_as(data.fault("damaged_item", "store_damage")["customer_id"])
    theirs = other.send_photo(data.photo(fault))
    reads(damaged(fault["order_id"], item))
    chat.say(f"My {item} in {fault['order_id']} came squashed.", photos=[theirs])
    assert case_of(theirs) is None
    assert all("photos" not in m["meta"].get("state", {}) for m in chat.stored())
