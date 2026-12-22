"""in whole chats: the independent reviewer (c20) on a case the router gates for review, through the chat
service, the real backend and the test database, on the scripted model.

a store miss told in a message with a second issue is gated ("several issues in one message"): the reviewer's
approve lets support refund it alone; an escalate, a revise against the amount, or no answer sends it to a person
with nothing paid; a revise that strikes an untrue point is looked at once more. the decision record keeps it all.
"""

import pytest
from psycopg.rows import dict_row

from hivemind_agents import replies
from hivemind_backend import db
from scripted import NO_EXTRA_CHECKS, careful_sheet, draft, issue

pytestmark = [pytest.mark.db]


@pytest.fixture
def rows(test_db_name):
    def query(sql: str, *args) -> list[dict]:
        with db.connect("admin", dbname=test_db_name, row_factory=dict_row) as conn:
            return conn.execute(sql, args).fetchall()
    return query


def claim_with_a_second_issue(chat_as, data, model):
    """the coriander of a store miss, and where another order of the same customer is."""
    fault = data.fault("missing_item", "store_miss")
    other = next(o for o in data.by_customer[fault["customer_id"]] if o["order_id"] != fault["order_id"])
    model.intakes.append(draft(issues=[issue("item_missing_or_wrong", order_id=fault["order_id"], items=["coriander"]),
                                       issue("where_is_my_order", order_id=other["order_id"])],
                               sentiment="negative"))
    model.intakes.append(NO_EXTRA_CHECKS)
    model.reconciles.append(careful_sheet)
    chat = chat_as(fault["customer_id"])
    done = chat.say(f"The coriander was missing from {fault['order_id']}. Also where is {other['order_id']}?")
    return fault, chat, done


def item_case(cases):
    return next(c for c in cases() if c["issue_type"] == "item_missing_or_wrong")


def record_of(rows, case_id) -> dict:
    (record,) = rows("select record from support.decision_records where case_id = %s", case_id)
    return record["record"]


def refunds_of(rows, case_id) -> list[dict]:
    return rows("select * from refunds_wallet.refunds where case_id = %s", case_id)


def reviews(model) -> list[dict]:
    return [c for c in model.calls if c["kind"] == "review"]


def test_the_reviewers_approve_lets_support_refund_alone(chat_as, data, model, cases, rows):
    fault, chat, done = claim_with_a_second_issue(chat_as, data, model)
    parts = chat.stored()[-1]["meta"]["parts"]
    assert parts[0]["kind"] == "refunded", parts[0]
    case = item_case(cases)
    assert case["state"] == "RESOLVED"
    (refund,) = refunds_of(rows, case["case_id"])
    assert refund["amount_paise"] == fault["expected"]["owed_paise"]
    body = record_of(rows, case["case_id"])
    assert body["route"] == "auto" and body["review"]["outcome"] == "approved"
    assert body["review"]["gate"] == ["review: several issues in one message"]
    assert body["route_why"] == ["review: several issues in one message", "the reviewer approved"]
    (call,) = reviews(model)
    assert "coriander was missing" not in call["prompt"].lower()  # never the customer's words
    assert any(e.get("text") == "Double-checking the next step" for e in chat.events if e["type"] == "progress")


def test_with_the_reviewer_switched_off_a_gated_case_goes_ahead_as_the_rules_allow_and_says_so(
        chat_as, data, model, cases, rows, service):
    """the other side: the same case with no reviewer (an evaluation run only)."""
    service.deps.reviewer = False
    model.reviews.append({"verdict": "escalate", "reasons": []})  # never asked
    fault, chat, done = claim_with_a_second_issue(chat_as, data, model)
    case = item_case(cases)
    (refund,) = refunds_of(rows, case["case_id"])
    assert (case["state"], refund["amount_paise"]) == ("RESOLVED", fault["expected"]["owed_paise"])
    body = record_of(rows, case["case_id"])
    assert body["route"] == "auto" and "review" not in body
    assert body["route_why"] == ["review: several issues in one message", "review: switched off (an evaluation run)"]
    assert reviews(model) == []


@pytest.mark.parametrize("answer", [
    {"verdict": "escalate", "reasons": [{"kind": "missing_evidence", "about": "R1", "why": "no packing record"}]},
    {"verdict": "revise", "reasons": [{"kind": "amount_exceeds_fact", "about": "R1", "why": "too much"}]},
    RuntimeError("400 bad request"),
])
def test_anything_but_an_approve_sends_the_claim_to_a_person_with_nothing_paid(chat_as, data, model, cases, rows,
                                                                              answer):
    model.reviews.append(answer)
    _, chat, _ = claim_with_a_second_issue(chat_as, data, model)
    part = chat.stored()[-1]["meta"]["parts"][0]
    assert part["kind"] == "waiting_for_person"
    case = item_case(cases)
    assert case["state"] == "AWAITING_HUMAN" and refunds_of(rows, case["case_id"]) == []
    body = record_of(rows, case["case_id"])
    assert (body["outcome"], body["route"], body["review"]["outcome"]) == ("to_a_person", "person", "to_a_person")
    assert body["proposal"]["total_paise"] > 0  # what was proposed stays for the person to see
    assert chat.stored()[-1]["text"].startswith(replies.with_a_person("item_missing_or_wrong"))


def test_a_struck_point_is_looked_at_once_more_and_left_out_of_the_reply(chat_as, data, model, cases, rows):
    model.reviews.append({"verdict": "revise", "reasons": [{"kind": "false_explanation", "about": "P1",
                                                            "why": "x"}]})
    model.reviews.append({"verdict": "approve", "reasons": []})
    _, chat, _ = claim_with_a_second_issue(chat_as, data, model)
    assert chat.stored()[-1]["meta"]["parts"][0]["kind"] == "refunded"
    body = record_of(rows, item_case(cases)["case_id"])
    assert body["review"]["outcome"] == "revised_then_approved" and len(body["review"]["rounds"]) == 2
    assert body["proposal"]["explanation_points"] == [] and len(body["review"]["struck_points"]) == 1
    assert len(reviews(model)) == 2


def test_a_claim_on_its_own_from_a_low_risk_customer_is_not_reviewed(chat_as, data, model, cases):
    fault = data.fault("missing_item", "store_miss")
    model.intakes.append(draft(issues=[issue("item_missing_or_wrong", order_id=fault["order_id"], items=["coriander"])],
                               sentiment="negative"))
    model.intakes.append(NO_EXTRA_CHECKS)
    model.reconciles.append(careful_sheet)
    done = chat_as(fault["customer_id"]).say(f"The coriander was missing from {fault['order_id']}.")
    assert done["message"]["kind"] == "refunded" and reviews(model) == []


# disputes: the first is worked again and reviewed, the second goes to a person


def say_claim(chat, model, fault, words):
    model.intakes.append(draft(issues=[issue("item_missing_or_wrong", order_id=fault["order_id"], items=[words])],
                               sentiment="negative"))
    model.intakes.append(NO_EXTRA_CHECKS)
    model.reconciles.append(careful_sheet)
    return chat.say(f"The {words} was missing from {fault['order_id']}.")


def events_of(rows, case_id):
    return [(e["type"], e["to_state"], e["reason"]) for e in rows(
        "select type, to_state, reason from support.case_events where case_id = %s order by seq", case_id)]


def test_a_disputed_claim_is_worked_again_and_a_second_dispute_goes_to_a_person(chat_as, data, model, cases, rows):
    fault = data.fault("missing_item", "store_miss")
    chat = chat_as(fault["customer_id"])
    assert say_claim(chat, model, fault, "coriander")["message"]["kind"] == "refunded"
    again = say_claim(chat, model, fault, "coriander")
    assert (again["message"]["kind"], again["case_state"]) == ("already_refunded", "RESOLVED"), again["message"]
    (case,) = cases()
    assert ("moved", "REOPENED", "customer_disputes") in events_of(rows, case["case_id"])
    calls_before = len(model.calls)
    model.intakes.append(draft(issues=[issue("item_missing_or_wrong", order_id=fault["order_id"],
                                             items=["coriander"])], sentiment="negative"))
    third = chat.say(f"I still say the coriander was missing from {fault['order_id']}!")
    assert (third["message"]["kind"], third["case_state"]) == ("waiting_for_person", "AWAITING_HUMAN")
    assert third["message"]["text"] == replies.with_a_person("item_missing_or_wrong")
    # intake, then the ticket's handoff summary and the note on the risk its first look found: no plan, no check,
    # no review
    assert [c["kind"] for c in model.calls[calls_before:]] == ["generate", "summary", "risk_note"]
    assert events_of(rows, case["case_id"])[-1] == ("moved", "AWAITING_HUMAN", "second_dispute")
    assert len(refunds_of(rows, case["case_id"])) == 1


def test_a_dispute_that_the_rules_pay_is_reviewed_and_paid_under_its_own_key(chat_as, data, model, cases, rows):
    fault = data.fault("missing_item", "store_miss")
    other = next(x for x in data.t["orders.order_lines"] if x["order_id"] == fault["order_id"] and x["line_no"] != 1)
    words = other["name"].split("(")[0].split(" ", 1)[1].lower()
    chat = chat_as(fault["customer_id"])
    assert say_claim(chat, model, fault, "coriander")["message"]["kind"] == "refunded"
    model.intakes += [draft(issues=[issue("item_missing_or_wrong", order_id=fault["order_id"],
                                          items=["coriander", words])], sentiment="negative"), NO_EXTRA_CHECKS]
    model.reconciles.append(careful_sheet)
    again = chat.say(f"No, the coriander and the {words} were both missing from {fault['order_id']}.")
    (case,) = cases()
    body = record_of_last(rows, case["case_id"])
    assert body["review"]["gate"] == ["review: the customer disputes an earlier outcome"], body.get("route_why")
    paid = rows("select idempotency_key from refunds_wallet.refunds where case_id = %s order by idempotency_key",
                case["case_id"])  # both on the same simulated minute: their times tie
    assert [p["idempotency_key"] for p in paid] == [f"{case['case_id']}:remedy:1", f"{case['case_id']}:remedy:2"]
    assert again["message"]["kind"] in ("refunded", "wallet_credited")


def test_other_items_of_the_order_are_a_claim_of_their_own_not_a_dispute(chat_as, data, model, cases, rows):
    fault = data.fault("missing_item", "store_miss")
    other = next(x for x in data.t["orders.order_lines"] if x["order_id"] == fault["order_id"] and x["line_no"] != 1)
    chat = chat_as(fault["customer_id"])
    assert say_claim(chat, model, fault, "coriander")["message"]["kind"] == "refunded"
    again = say_claim(chat, model, fault, other["name"].split("(")[0].split(" ", 1)[1].lower())
    first, second = sorted(cases(), key=lambda c: c["case_id"] == again["message"]["case_id"])
    assert "REOPENED" not in [e[1] for e in events_of(rows, first["case_id"])]
    paid = [rows("select idempotency_key from refunds_wallet.refunds where case_id = %s", c["case_id"])
            for c in (first, second)]
    assert [[p["idempotency_key"] for p in x] for x in paid] == [
        [f"{first['case_id']}:remedy:1"], [f"{second['case_id']}:remedy:1"]]


def record_of_last(rows, case_id) -> dict:
    return rows("select record from support.decision_records where case_id = %s order by seq desc limit 1",
                case_id)[0]["record"]
