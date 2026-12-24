"""tickets (the business's side), the executive's console, approvals and the events hivemind reads, on the
seeded test database.

one ticket per case, opened only on a case a person decides; the console opens only with a console token; an
approval pays only its parts at no more than approved, once, before it expires, and the records are checked again
when it is used; every decision and every settled refund is an event, read in order with hivemind's service
token.
"""


import pytest
from fastapi.testclient import TestClient
from psycopg.rows import dict_row

from hivemind_backend import db, tickets
from hivemind_backend.app import app
from test_contract import (bearer, check_body, check_problem, console, owner, person_case, service,
                           service_token, store_miss)

pytestmark = pytest.mark.db


@pytest.fixture(scope="module")
def client(test_db):
    return TestClient(app)


@pytest.fixture(autouse=True)
def clean(clean_chat_state, clean_actions):
    yield


def rows(sql: str, *args) -> list[dict]:
    with db.connect("admin", row_factory=dict_row) as conn:
        return conn.execute(sql, args).fetchall()


def admin(sql: str, *args) -> None:
    with db.connect("admin") as conn:
        conn.execute(sql, args)


def ticket_for(client, t, issue_type: str, order_id: str | None, claims=(), customer: str | None = None,
               reason: str = "decided_a_person") -> tuple[dict, dict]:
    headers = bearer(customer or owner(t, order_id))
    case_id = person_case(client, headers, issue_type, order_id)
    body = {"case_id": case_id, "reason": reason, "summary": "summary", "risk_explanation": "band low",
            "handoff": {"claims": [{"part": p, "status": "uncorroborated"} for p in claims]}}
    made = client.post("/v1/tickets", json=body, headers=headers)
    return check_body("/v1/tickets", made, "post"), headers


def decide(client, ticket_id: str, body: dict, status: int = 200) -> dict:
    response = client.post(f"/v1/console/tickets/{ticket_id}/decision", json=body, headers=console())
    if status == 200:
        return check_body("/v1/console/tickets/{ticket_id}/decision", response, "post")
    return check_problem("/v1/console/tickets/{ticket_id}/decision", response, status, "post")


def act(client, headers, case_id: str, approval_id: str, path: str = "/v1/actions/refunds", **body):
    """as hivemind does on a person's approval: the case to actioning, then the action under the approval's key."""
    client.post(f"/v1/cases/{case_id}/state", json={"state": "ACTIONING", "reason": "person_approved"},
                headers=headers)
    return client.post(path, json={"case_id": case_id, "approval_id": approval_id, **body},
                       headers={**headers, "Idempotency-Key": f"{case_id}:approval:{approval_id}"})


def missing_line(t) -> tuple[str, str, int]:
    return store_miss(t)


# one ticket per case


def test_one_ticket_per_case_a_second_hand_over_updates_it(client, test_db):
    order_id, part, _ = missing_line(test_db)
    first, headers = ticket_for(client, test_db, "item_missing_or_wrong", order_id, [part])
    assert first["opened"] and first["status"] == "OPEN" and first["priority"] == "normal"
    again = client.post("/v1/tickets", headers=headers, json={"case_id": first["case_id"], "reason": "second_dispute",
                                                              "summary": "newer", "handoff": {}})
    again = check_body("/v1/tickets", again, "post")
    assert not again["opened"] and again["ticket_id"] == first["ticket_id"] and again["summary"] == "newer"
    assert [r["type"] for r in rows("select type from support.ticket_events where ticket_id = %s order by seq",
                                    first["ticket_id"])] == ["opened", "updated"]
    assert len(rows("select 1 from support.tickets where case_id = %s", first["case_id"])) == 1


def reword(client, headers, ticket_id: str, status: int = 200, **body):
    path = "/v1/tickets/{ticket_id}/words"
    response = client.patch(path.format(ticket_id=ticket_id), headers=headers,
                            json={"instead_of": "summary", "summary": "in better words", **body})
    return (check_body(path, response, "patch") if status == 200 else
            check_problem(path, response, status, "patch"))


def test_better_words_change_only_the_summary_and_the_explanation(client, test_db):
    order_id, part, _ = missing_line(test_db)
    made, headers = ticket_for(client, test_db, "item_missing_or_wrong", order_id, [part])
    after = reword(client, headers, made["ticket_id"], risk_explanation="no signal")
    assert after == {**{k: v for k, v in made.items() if k != "opened"}, "summary": "in better words",
                     "risk_explanation": "no signal"}
    assert [e["type"] for e in rows("select type from support.ticket_events where ticket_id = %s",
                                    made["ticket_id"])] == ["opened"]
    reword(client, headers, made["ticket_id"], 409)  # its summary is another one by now
    kept = reword(client, headers, made["ticket_id"], instead_of="in better words", summary="again")
    assert (kept["summary"], kept["risk_explanation"]) == ("again", "no signal")  # none given: the old one stays


def test_a_decided_ticket_or_another_customers_gets_no_new_words(client, test_db):
    order_id, part, _ = missing_line(test_db)
    made, headers = ticket_for(client, test_db, "item_missing_or_wrong", order_id, [part])
    stranger = next(c["customer_id"] for c in test_db["customer.customers"] if c["customer_id"] != owner(test_db, order_id))
    reword(client, bearer(stranger), made["ticket_id"], 404)
    decide(client, made["ticket_id"], {"decision": "reject", "reason": "cannot_be_confirmed"})
    reword(client, headers, made["ticket_id"], 409)
    assert rows("select summary from support.tickets where ticket_id = %s", made["ticket_id"]) == [
        {"summary": "summary"}]


def test_a_ticket_opens_only_on_a_case_a_person_decides(client, test_db):
    order_id, _, _ = missing_line(test_db)
    headers = bearer(owner(test_db, order_id))
    case_id = client.post("/v1/cases", headers=headers, json={"issue_type": "item_missing_or_wrong",
                                                                 "order_id": order_id}).json()["case_id"]
    response = client.post("/v1/tickets", headers=headers, json={"case_id": case_id, "reason": "x", "summary": "s"})
    check_problem("/v1/tickets", response, 409, "post")


def test_another_customers_case_gets_no_ticket_from_them(client, test_db):
    order_id, part, _ = missing_line(test_db)
    ticket, _ = ticket_for(client, test_db, "item_missing_or_wrong", order_id, [part])
    stranger = next(c["customer_id"] for c in test_db["customer.customers"] if c["customer_id"] != owner(test_db, order_id))
    response = client.post("/v1/tickets", headers=bearer(stranger),
                           json={"case_id": ticket["case_id"], "reason": "x", "summary": "s"})
    check_problem("/v1/tickets", response, 404, "post")


def test_tickets_need_their_scope(client, test_db):
    order_id, _, _ = missing_line(test_db)
    response = client.post("/v1/tickets", headers=bearer(owner(test_db, order_id), scopes=["cases:write:self"]),
                           json={"case_id": "CASE-0123456789AB", "reason": "x", "summary": "s"})
    check_problem("/v1/tickets", response, 403, "post")


def test_a_safety_message_gets_a_high_priority_ticket_listed_first(client, test_db):
    order_id, part, _ = missing_line(test_db)
    ticket_for(client, test_db, "item_missing_or_wrong", order_id, [part])
    customer = test_db["customer.customers"][0]["customer_id"]
    headers = bearer(customer)
    case_id = client.post("/v1/cases", headers=headers, json={"issue_type": "safety"}).json()["case_id"]
    assert client.post(f"/v1/cases/{case_id}/state", headers=headers, json={"state": "ESCALATED"}).status_code == 200
    made = client.post("/v1/tickets", headers=headers, json={"case_id": case_id, "reason": "safety",
                                                              "summary": "safety", "handoff": {}})
    assert check_body("/v1/tickets", made, "post")["priority"] == "high"
    listed = check_body("/v1/console/tickets", client.get("/v1/console/tickets", headers=console()))["tickets"]
    assert listed[0]["case_id"] == case_id and listed[0]["issue_type"] == "safety" and len(listed) == 2


# the console


def test_the_console_opens_only_with_a_console_token(client, test_db):
    customer = test_db["customer.customers"][0]["customer_id"]
    check_problem("/v1/console/tickets", client.get("/v1/console/tickets", headers=bearer(customer)), 401)
    session = client.post("/v1/identity/sessions", json={"customer_id": customer}).json()["session_token"]
    check_problem("/v1/console/tickets", client.get("/v1/console/tickets",
                                                    headers={"Authorization": f"Bearer {session}"}), 401)
    check_problem("/v1/me", client.get("/v1/me", headers=console()), 401)  # and opens no customer's data
    signed_in = client.post("/v1/console/sessions", json={"executive_id": "EXEC-02"}).json()
    assert client.get("/v1/console/tickets", headers={"Authorization": f"Bearer {signed_in['console_token']}"}
                      ).status_code == 200
    check_problem("/v1/console/sessions", client.post("/v1/console/sessions", json={"executive_id": "EXEC-99"}),
                  404, "post")


def test_the_ticket_shows_what_may_be_approved_up_to_the_records(client, test_db):
    order_id, part, value = missing_line(test_db)
    ticket, _ = ticket_for(client, test_db, "item_missing_or_wrong", order_id, [part, "line:99"])
    view = check_body("/v1/console/tickets/{ticket_id}", client.get(f"/v1/console/tickets/{ticket['ticket_id']}",
                                                                     headers=console()))
    assert view["claimable"] == [{"part": part, "name": view["claimable"][0]["name"], "max_amount_paise": value}]
    assert view["case"]["order_id"] == order_id and [e["type"] for e in view["events"]] == ["opened"]


def test_a_case_file_naming_no_part_leaves_every_line_open(client, test_db):
    order_id, _, _ = missing_line(test_db)
    ticket, _ = ticket_for(client, test_db, "item_missing_or_wrong", order_id)
    view = client.get(f"/v1/console/tickets/{ticket['ticket_id']}", headers=console()).json()
    lines = [x for x in test_db["orders.order_lines"] if x["order_id"] == order_id]
    assert sorted(p["part"] for p in view["claimable"]) == sorted(f"line:{x['line_no']}" for x in lines)


# decisions


def test_a_rejection_needs_a_reason_from_the_list(client, test_db):
    order_id, part, _ = missing_line(test_db)
    ticket, _ = ticket_for(client, test_db, "item_missing_or_wrong", order_id, [part])
    decide(client, ticket["ticket_id"], {"decision": "reject", "reason": "the customer lies"}, 422)
    decide(client, ticket["ticket_id"], {"decision": "reject", "reason": "too_late_to_cancel"}, 422)  # not a cancellation
    made = decide(client, ticket["ticket_id"], {"decision": "reject", "reason": "records_show_it_arrived"})
    assert made["status"] == "REJECTED" and made["decided_by"] == "EXEC-01"
    decide(client, ticket["ticket_id"], {"decision": "reject", "reason": "records_show_it_arrived"}, 409)


@pytest.mark.parametrize("question", ["Your risk score is high; why?", "Is this a fake claim?", "ok?"])
def test_a_question_that_accuses_or_says_nothing_is_refused(client, test_db, question):
    order_id, part, _ = missing_line(test_db)
    ticket, _ = ticket_for(client, test_db, "item_missing_or_wrong", order_id, [part])
    decide(client, ticket["ticket_id"], {"decision": "ask", "question": question}, 422)


def test_a_question_waits_for_the_customers_answer(client, test_db):
    order_id, part, _ = missing_line(test_db)
    ticket, headers = ticket_for(client, test_db, "item_missing_or_wrong", order_id, [part])
    asked = decide(client, ticket["ticket_id"], {"decision": "ask", "question": "Was the bag sealed when it came?"})
    assert asked["status"] == "INFO_REQUESTED"
    decide(client, ticket["ticket_id"], {"decision": "reject", "reason": "cannot_be_confirmed"}, 409)
    answered = client.post(f"/v1/tickets/{ticket['ticket_id']}/events", headers=headers,
                           json={"type": "customer_answer", "text": "yes, sealed"})
    assert check_body("/v1/tickets/{ticket_id}/events", answered, "post")["status"] == "OPEN"
    again = client.post(f"/v1/tickets/{ticket['ticket_id']}/events", headers=headers,
                        json={"type": "customer_answer", "text": "again"})
    check_problem("/v1/tickets/{ticket_id}/events", again, 409, "post")


def test_an_approval_over_the_records_or_off_the_claim_is_refused(client, test_db):
    order_id, part, value = missing_line(test_db)
    ticket, _ = ticket_for(client, test_db, "item_missing_or_wrong", order_id, [part])
    decide(client, ticket["ticket_id"], {"decision": "approve", "way": "wallet_credit",
                                         "parts": [{"part": part, "amount_paise": value + 1}]}, 422)
    decide(client, ticket["ticket_id"], {"decision": "approve", "way": "wallet_credit",
                                         "parts": [{"part": "line:99", "amount_paise": 100}]}, 422)
    decide(client, ticket["ticket_id"], {"decision": "approve", "way": "cancel"}, 422)  # not a cancellation case
    assert rows("select 1 from actions.approvals") == []


# approvals and the gateway


def test_an_approval_pays_its_parts_once(client, test_db):
    order_id, part, value = missing_line(test_db)
    ticket, headers = ticket_for(client, test_db, "item_missing_or_wrong", order_id, [part])
    made = decide(client, ticket["ticket_id"], {"decision": "approve", "way": "refund_to_source",
                                                "parts": [{"part": part, "amount_paise": value}]})
    approval_id = made["decision"]["approval_id"]
    paid = act(client, headers, ticket["case_id"], approval_id, parts=[{"part": part, "amount_paise": value}])
    refund = check_body("/v1/actions/refunds", paid, "post", 201)
    assert refund["amount_paise"] == value and refund["parts"][0]["basis"] == "approved_by_person"
    (row,) = rows("select route, status from refunds_wallet.refunds where refund_id = %s", refund["refund_id"])
    assert row == {"route": "person", "status": "INITIATED"}
    (record,) = rows("select record from support.decision_records where decision_record_id = %s",
                     refund["decision_record_id"])
    assert record["record"]["approval"] == {"approval_id": approval_id, "approved_by": "EXEC-01",
                                            "ticket_id": ticket["ticket_id"]}
    replay = client.post("/v1/actions/refunds", headers={**headers, "Idempotency-Key":
                                                         f"{ticket['case_id']}:approval:{approval_id}"},
                         json={"case_id": ticket["case_id"], "approval_id": approval_id,
                               "parts": [{"part": part, "amount_paise": value}]})
    assert replay.json()["replayed"] and replay.json()["refund_id"] == refund["refund_id"]
    other_key = client.post("/v1/actions/refunds", headers={**headers, "Idempotency-Key":
                                                            f"{ticket['case_id']}:remedy:9"},
                            json={"case_id": ticket["case_id"], "approval_id": approval_id,
                                  "parts": [{"part": part, "amount_paise": value}]})
    assert "already used" in check_problem("/v1/actions/refunds", other_key, 409, "post")["detail"]


def test_an_approval_covers_only_its_parts_and_amounts(client, test_db):
    order_id, part, value = missing_line(test_db)
    ticket, headers = ticket_for(client, test_db, "item_missing_or_wrong", order_id, [part])
    made = decide(client, ticket["ticket_id"], {"decision": "approve", "way": "wallet_credit",
                                                "parts": [{"part": part, "amount_paise": value - 1}]})
    approval_id = made["decision"]["approval_id"]
    more = act(client, headers, ticket["case_id"], approval_id, "/v1/actions/wallet-credits",
               parts=[{"part": part, "amount_paise": value}])
    check_problem("/v1/actions/wallet-credits", more, 403, "post")
    to_card = act(client, headers, ticket["case_id"], approval_id, parts=[{"part": part, "amount_paise": value - 1}])
    check_problem("/v1/actions/refunds", to_card, 403, "post")  # approved to the wallet, not the card
    assert rows("select used_at from actions.approvals where approval_id = %s", approval_id) == [{"used_at": None}]


def test_an_expired_approval_is_refused(client, test_db):
    order_id, part, value = missing_line(test_db)
    ticket, headers = ticket_for(client, test_db, "item_missing_or_wrong", order_id, [part])
    approval_id = decide(client, ticket["ticket_id"], {"decision": "approve", "way": "wallet_credit", "parts": [
        {"part": part, "amount_paise": value}]})["decision"]["approval_id"]
    admin("update actions.approvals set expires_at = (select now from public.sim_clock) - interval '1 minute'")
    late = act(client, headers, ticket["case_id"], approval_id, "/v1/actions/wallet-credits",
               parts=[{"part": part, "amount_paise": value}])
    assert "expired" in check_problem("/v1/actions/wallet-credits", late, 409, "post")["detail"]


def test_s33_a_part_paid_since_the_approval_is_not_paid_again(client, test_db):
    """the executive approved hours ago; meanwhile the part was refunded on another case: the business's own check
    refuses, and the approval stays unused for the executive to look at again."""
    order_id, part, value = missing_line(test_db)
    ticket, headers = ticket_for(client, test_db, "item_missing_or_wrong", order_id, [part])
    approval_id = decide(client, ticket["ticket_id"], {"decision": "approve", "way": "wallet_credit", "parts": [
        {"part": part, "amount_paise": value}]})["decision"]["approval_id"]
    admin("insert into refunds_wallet.refunds (refund_id, order_id, amount_paise, destination, status, reason, "
          "case_id, created_at, customer_id, route, idempotency_key) select 'RF-S33000000001', %s, %s, 'wallet', "
          "'COMPLETED', 'meanwhile', null, now, %s, 'person', 'meanwhile' from public.sim_clock",
          order_id, value, owner(test_db, order_id))
    admin("insert into refunds_wallet.refund_parts (refund_id, order_id, part, amount_paise, basis) values "
          "('RF-S33000000001', %s, %s, %s, 'approved_by_person')", order_id, part, value)
    late = act(client, headers, ticket["case_id"], approval_id, "/v1/actions/wallet-credits",
               parts=[{"part": part, "amount_paise": value}])
    check_problem("/v1/actions/wallet-credits", late, 409, "post")
    assert rows("select used_at from actions.approvals where approval_id = %s", approval_id) == [{"used_at": None}]
    assert rows("select count(*) as n from refunds_wallet.refunds where order_id = %s and case_id = %s",
                order_id, ticket["case_id"]) == [{"n": 0}]


def test_s33_an_approved_cancel_is_refused_once_the_order_left_the_store(client, test_db):
    order = next(o for o in test_db["orders.orders"] if o["status"] == "PACKING")
    ticket, headers = ticket_for(client, test_db, "cancellation", order["order_id"])
    approval_id = decide(client, ticket["ticket_id"], {"decision": "approve", "way": "cancel"})["decision"][
        "approval_id"]
    admin("update orders.orders set status = 'OUT_FOR_DELIVERY' where order_id = %s", order["order_id"])
    try:
        late = act(client, headers, ticket["case_id"], approval_id, "/v1/actions/cancellations")
        check_problem("/v1/actions/cancellations", late, 409, "post")
    finally:
        admin("update orders.orders set status = 'PACKING' where order_id = %s", order["order_id"])


def test_the_console_offers_to_cancel_only_an_order_the_business_would_still_cancel(client, test_db):
    """before, every cancellation ticket offered it, and once the order had left the store the business refused it"""
    order = next(o for o in test_db["orders.orders"] if o["status"] == "PACKING")
    ticket, _ = ticket_for(client, test_db, "cancellation", order["order_id"])

    def offered() -> bool:
        return client.get(f"/v1/console/tickets/{ticket['ticket_id']}", headers=console()).json()["can_cancel"]

    assert offered()
    admin("update orders.orders set status = 'OUT_FOR_DELIVERY' where order_id = %s", order["order_id"])
    try:
        assert not offered()
    finally:
        admin("update orders.orders set status = 'PACKING' where order_id = %s", order["order_id"])
    missing = ticket_for(client, test_db, "item_missing_or_wrong", order["order_id"])[0]
    assert not client.get(f"/v1/console/tickets/{missing['ticket_id']}", headers=console()).json()["can_cancel"]


def test_an_approved_cancel_while_packing_cancels_and_refunds(client, test_db):
    order = next(o for o in test_db["orders.orders"] if o["status"] == "PACKING")
    ticket, headers = ticket_for(client, test_db, "cancellation", order["order_id"])
    decide(client, ticket["ticket_id"], {"decision": "approve", "way": "cancel", "parts": [
        {"part": "line:1", "amount_paise": 100}]}, 422)  # a cancel names no parts
    approval_id = decide(client, ticket["ticket_id"], {"decision": "approve", "way": "cancel"})["decision"][
        "approval_id"]
    made = check_body("/v1/actions/cancellations",
                      act(client, headers, ticket["case_id"], approval_id, "/v1/actions/cancellations"), "post", 201)
    assert made["status"] == "CANCELLED" and made["refund"]["amount_paise"] == order["total_paise"]


# events


def test_decisions_and_settled_refunds_are_events_read_in_order(client, test_db):
    order_id, part, value = missing_line(test_db)
    ticket, headers = ticket_for(client, test_db, "item_missing_or_wrong", order_id, [part])
    approval_id = decide(client, ticket["ticket_id"], {"decision": "approve", "way": "refund_to_source", "parts": [
        {"part": part, "amount_paise": value}]})["decision"]["approval_id"]
    refund = act(client, headers, ticket["case_id"], approval_id, parts=[{"part": part, "amount_paise": value}]).json()
    generated = rows("select refund_id from refunds_wallet.refunds where status = 'INITIATED' and "
                     "idempotency_key is null")
    with db.connect("backend", row_factory=dict_row) as conn:
        now = conn.execute("select now from public.sim_clock").fetchone()["now"]
        settled = tickets.settle_refunds(conn, now)
    assert [s["refund_id"] for s in settled] == [refund["refund_id"]]
    assert rows("select refund_id from refunds_wallet.refunds where status = 'INITIATED' and "
                "idempotency_key is null") == generated  # the generated history stays as it was
    events = check_body("/v1/events", client.get("/v1/events", headers=service()))["events"]
    assert [e["type"] for e in events] == ["ticket.updated", "refund.initiated", "refund.settled"]
    assert [e["seq"] for e in events] == sorted(e["seq"] for e in events)
    assert events[0]["data"]["approval_id"] == approval_id and events[0]["subject"] == ticket["case_id"]
    later = client.get("/v1/events", params={"after": events[0]["seq"]}, headers=service()).json()["events"]
    assert [e["type"] for e in later] == ["refund.initiated", "refund.settled"]


def test_events_open_only_with_the_service_token(client, test_db):
    customer = test_db["customer.customers"][0]["customer_id"]
    check_problem("/v1/events", client.get("/v1/events", headers=bearer(customer)), 401)
    check_problem("/v1/events", client.get("/v1/events", headers=console()), 401)
    no_scope = {"Authorization": f"Bearer {service_token(scopes=())}"}
    check_problem("/v1/events", client.get("/v1/events", headers=no_scope), 403)
    someone = {"Authorization": f"Bearer {service_token(subject=customer)}"}
    check_problem("/v1/events", client.get("/v1/events", headers=someone), 401)
    long_lived = {"Authorization": f"Bearer {service_token(minutes=31)}"}
    check_problem("/v1/events", client.get("/v1/events", headers=long_lived), 401)
    check_problem("/v1/me", client.get("/v1/me", headers=service()), 401)  # and it opens no customer's data


# the ticket's life


def test_a_refused_action_opens_the_ticket_again_and_a_closed_one_reopens_with_its_case(client, test_db):
    order_id, part, value = missing_line(test_db)
    ticket, headers = ticket_for(client, test_db, "item_missing_or_wrong", order_id, [part])
    decide(client, ticket["ticket_id"], {"decision": "approve", "way": "wallet_credit", "parts": [
        {"part": part, "amount_paise": value}]})
    events = f"/v1/tickets/{ticket['ticket_id']}/events"
    refused = client.post(events, headers=headers, json={"type": "action_refused", "detail": "paid meanwhile"})
    assert refused.json()["status"] == "OPEN"
    decide(client, ticket["ticket_id"], {"decision": "reject", "reason": "already_put_right"})
    assert client.post(events, headers=headers, json={"type": "closed"}).json()["status"] == "CLOSED"
    check_problem("/v1/tickets/{ticket_id}/events", client.post(events, headers=headers, json={"type": "closed"}),
                  409, "post")
    case = f"/v1/cases/{ticket['case_id']}/state"
    for state in ("DECIDING", "RESOLVED"):
        client.post(case, headers=headers, json={"state": state})
    reopened = client.post("/v1/cases", headers=headers, json={"issue_type": "item_missing_or_wrong",
                                                                "order_id": order_id, "reopen": True}).json()
    assert reopened["case_id"] == ticket["case_id"] and reopened["ticket_status"] == "CLOSED"
    for state in ("INVESTIGATING", "AWAITING_HUMAN"):
        client.post(case, headers=headers, json={"state": state})
    again = client.post("/v1/tickets", headers=headers, json={"case_id": ticket["case_id"], "reason": "second_dispute",
                                                              "summary": "again", "handoff": {}}).json()
    assert again["ticket_id"] == ticket["ticket_id"] and again["status"] == "OPEN" and again["decision"] is None
    assert rows("select type from support.ticket_events where ticket_id = %s order by seq desc limit 1",
                ticket["ticket_id"]) == [{"type": "reopened"}]


def test_only_the_business_keeps_tickets_and_approvals(test_db):
    import psycopg

    for table in ("support.tickets", "actions.approvals", "notifications.notifications_outbox"):
        with db.connect("agent") as conn:
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(f"select 1 from {table}")
