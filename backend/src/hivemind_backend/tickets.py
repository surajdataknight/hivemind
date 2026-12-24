"""tickets (the business's side) and the customer care executive's console.

- one ticket per case (a unique index): hivemind opens it with the case file it hands over; opening it again updates
  it, and a case reopened after its ticket was decided opens the same ticket again.
- the executive approves (what may be paid, up to the most the business's records allow, or the cancellation, or
  "taken up" when nothing is owed), rejects with a reason the customer can be told, or asks the customer a question.
  an approval is a row the business keeps (actions.approvals): bound to the case, the remedy, the parts and their
  amounts, single use, with an expiry on the business's clock. the action gateway acts on a person's case only
  with it.
- each decision, and each refund the payment gateway settles, writes an outbox event in the same database step;
  hivemind reads them in order (`events`) and resumes the case.
- every change is kept as a ticket event, in order.
"""

import re
from datetime import datetime, timedelta, UTC
from uuid import uuid4

from psycopg.types.json import Jsonb

from hivemind_backend import eligibility, gateway, promotions
from hivemind_backend.auth import Caller
from hivemind_backend.db import Conn, found
from hivemind_backend.gateway import CANCELLABLE_WITH_APPROVAL as CANCELLABLE

# made-up customer care executives for the fake console sign-in (no password, like the customers')
EXECUTIVES = {"EXEC-01": "Asha Verma (made up)", "EXEC-02": "Rohan Iyer (made up)",
              "EXEC-03": "Meera Pillai (made up)"}
OPEN = ("OPEN", "INFO_REQUESTED")
FOR_A_PERSON = ("AWAITING_HUMAN", "ESCALATED")
APPROVAL_TTL = timedelta(hours=72)
# what the executive may give as the reason for turning a claim down; hivemind tells the customer in its own fixed
# words, never the executive's
REJECT_REASONS = ("records_show_it_arrived", "records_show_no_fault", "already_put_right", "cannot_be_confirmed",
                  "too_late_to_cancel")
# a question to the customer goes into the chat: it must not accuse
ACCUSING = re.compile(r"(?i)\b(risk\w*|fraud\w*|suspicio\w*|scor(e|es|ed|ing)|flagged|abus\w*|blacklist\w*|"
                      r"lie|lying|liar|fake)\b")
TICKET_COLUMNS = ("ticket_id, case_id, status, priority, summary, reason, handoff, risk_explanation, decision, "
                  "decided_by, created_at, updated_at")


class Refused(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


def add_event(conn: Conn, ticket_id: str, type_: str, payload: dict, by: str, now: datetime) -> None:
    conn.execute("insert into support.ticket_events (event_id, ticket_id, type, payload, at, by_whom) "
                 "values (%s, %s, %s, %s, %s, %s)", ("TE-" + uuid4().hex[:12].upper(), ticket_id, type_,
                                                     Jsonb(payload), now, by))


def outbox(conn: Conn, module: str, type_: str, subject: str, data: dict, now: datetime) -> None:
    gateway.outbox(conn, module, type_, subject, data, now, None)


# hivemind's side: open the ticket, and add what the customer says to it


def open_ticket(conn: Conn, who: Caller, body, now: datetime) -> dict:
    """the case's ticket, opened or updated. the case must be waiting for a person."""
    with conn.transaction():
        case = conn.execute("select case_id, state, issue_type from support.cases where case_id = %s and "
                            "customer_id = %s for update", (body.case_id, who.customer_id)).fetchone()
        if case is None:
            raise Refused(404, f"case {body.case_id} does not exist")
        if case["state"] not in FOR_A_PERSON:
            raise Refused(409, f"case {body.case_id} is {case['state']}; a ticket opens only on a case a person "
                               "decides")
        priority = "high" if case["issue_type"] in ("safety", "legal") else "normal"
        row = conn.execute(f"select {TICKET_COLUMNS} from support.tickets where case_id = %s for update",
                           (body.case_id,)).fetchone()
        fields = (body.summary, body.reason, Jsonb(body.handoff), body.risk_explanation, priority, now)
        if row is None:
            row = found(conn.execute(
                "insert into support.tickets (ticket_id, case_id, status, summary, reason, handoff, risk_explanation, "
                f"priority, created_at, updated_at) values (%s, %s, 'OPEN', %s, %s, %s, %s, %s, %s, %s) "
                f"returning {TICKET_COLUMNS}", ("TKT-" + uuid4().hex[:10].upper(), body.case_id, *fields[:5], now,
                                                now)).fetchone())
            add_event(conn, row["ticket_id"], "opened", {"reason": body.reason}, "hivemind", now)
            return {**row, "opened": True}
        again = row["status"] not in OPEN
        row = found(conn.execute(
            "update support.tickets set summary = %s, reason = %s, handoff = %s, risk_explanation = %s, priority = %s, "
            "updated_at = %s, status = case when status in ('OPEN', 'INFO_REQUESTED') then status else 'OPEN' end, "
            "decision = case when status in ('OPEN', 'INFO_REQUESTED') then decision end, "
            f"decided_by = case when status in ('OPEN', 'INFO_REQUESTED') then decided_by end where ticket_id = %s "
            f"returning {TICKET_COLUMNS}", (*fields, row["ticket_id"])).fetchone())
        add_event(conn, row["ticket_id"], "reopened" if again else "updated", {"reason": body.reason}, "hivemind", now)
        return {**row, "opened": False}


def reword(conn: Conn, who: Caller, ticket_id: str, body) -> dict:
    """other words for the summary and the risk explanation of a ticket no one has decided, and nothing else of it.
    `instead_of` is the summary they replace: a ticket handed over again meanwhile has a new one, and keeps it."""
    row = conn.execute(
        f"update support.tickets t set summary = %s, risk_explanation = coalesce(%s, t.risk_explanation) "
        "from support.cases c where c.case_id = t.case_id and t.ticket_id = %s and c.customer_id = %s "
        "and t.status = any(%s) and t.summary = %s "
        f"returning {', '.join('t.' + c for c in TICKET_COLUMNS.split(', '))}",
        (body.summary, body.risk_explanation, ticket_id, who.customer_id, list(OPEN), body.instead_of)).fetchone()
    if row is not None:
        return row
    mine = conn.execute("select 1 from support.tickets t join support.cases c using (case_id) where t.ticket_id = %s "
                        "and c.customer_id = %s", (ticket_id, who.customer_id)).fetchone()
    if mine is None:
        raise Refused(404, f"ticket {ticket_id} does not exist")
    raise Refused(409, f"ticket {ticket_id} was decided or handed over again meanwhile")


def customer_event(conn: Conn, who: Caller, ticket_id: str, body, now: datetime) -> dict:
    """what happened on hivemind's side: the customer wrote again or answered the executive's question, the action
    the executive approved was refused by the gateway (the ticket opens again), or the case was told and closed."""
    with conn.transaction():
        row = conn.execute(
            f"select {', '.join('t.' + c for c in TICKET_COLUMNS.split(', '))} from support.tickets t join "
            "support.cases c using (case_id) where t.ticket_id = %s and c.customer_id = %s for update of t",
            (ticket_id, who.customer_id)).fetchone()
        if row is None:
            raise Refused(404, f"ticket {ticket_id} does not exist")
        status = row["status"]
        if body.type == "customer_answer":
            if status != "INFO_REQUESTED":
                raise Refused(409, f"ticket {ticket_id} asked the customer nothing")
            status = "OPEN"
        elif body.type == "action_refused":
            if status != "APPROVED":
                raise Refused(409, f"ticket {ticket_id} has no approval to act on")
            status = "OPEN"
        elif body.type == "closed":
            if status not in ("APPROVED", "REJECTED"):
                raise Refused(409, f"ticket {ticket_id} is not decided")
            status = "CLOSED"
        payload = {k: v for k, v in (("text", body.text), ("detail", body.detail)) if v}
        add_event(conn, ticket_id, body.type, payload, "customer" if body.type.startswith("customer") else "hivemind",
                  now)
        return found(conn.execute(f"update support.tickets set status = %s, updated_at = %s where ticket_id = %s "
                                  f"returning {TICKET_COLUMNS}", (status, now, ticket_id)).fetchone())


# the executive's side


def claimable(conn: Conn, case: dict, handoff: dict) -> list[dict]:
    """the parts of the claim an executive may approve, each with the most the business's records allow: an order
    line's value, an extra capture, a failed debit that kept money, an owed coupon difference. a case file that
    names no part (the checks did not get that far) leaves every part of that kind open. a part already refunded is
    left out; amounts never come from the ticket."""
    order_id = case["order_id"]
    if order_id is None:
        return []
    paid = eligibility.refunded_parts(conn, order_id)
    lines = {f"line:{r['line_no']}": r for r in conn.execute(
        "select line_no, name, qty, unit_paise from orders.order_lines where order_id = %s", (order_id,)).fetchall()}
    extra = eligibility.extra_captures(conn, order_id)
    debits = eligibility.failed_debits(conn, order_id)
    named = [c.get("part", "") for c in handoff.get("claims", [])]
    if not named:
        kind = case["issue_type"]
        if kind in ("item_missing_or_wrong", "quality", "refund"):
            named += list(lines)
        if kind in ("payment_failed", "refund"):
            named += [f"capture:{c}" for c in extra] + [f"intent:{i}" for i in debits]
    out: list[dict] = []
    for part in named:
        if part in paid or any(o["part"] == part for o in out):
            continue
        if part in lines:
            line = lines[part]
            out.append({"part": part, "name": line["name"], "max_amount_paise": int(line["qty"] * line["unit_paise"])})
        elif part.startswith("capture:") and part[8:] in extra:
            out.append({"part": part, "name": "a second charge", "max_amount_paise": extra[part[8:]]})
        elif part.startswith("intent:") and part[7:] in debits:
            out.append({"part": part, "name": "a failed payment that took money", "max_amount_paise": debits[part[7:]]})
    code = handoff.get("coupon_code")
    if case["issue_type"] == "offers_coupons" and code and "order" not in paid:
        order = found(conn.execute("select order_id, customer_id, item_total_paise, delivery_fee_paise, "
                                   "discount_paise, coupon_code, placed_at from orders.orders where order_id = %s",
                                   (order_id,)).fetchone())
        owed = promotions.difference(conn, order, code)
        if owed > 0:
            out.append({"part": "order", "name": f"the discount coupon {code} should have given",
                        "max_amount_paise": owed})
    return out


def decide(conn: Conn, executive_id: str, ticket_id: str, body, now: datetime) -> dict:
    """the executive's decision on an open ticket, its approval if it pays or cancels, and the event hivemind reads."""
    with conn.transaction():
        row = conn.execute(f"select {TICKET_COLUMNS} from support.tickets where ticket_id = %s for update",
                           (ticket_id,)).fetchone()
        if row is None:
            raise Refused(404, f"ticket {ticket_id} does not exist")
        if row["status"] != "OPEN":
            raise Refused(409, f"ticket {ticket_id} is {row['status']}; only an open ticket can be decided")
        case = found(conn.execute("select case_id, customer_id, order_id, issue_type, state from support.cases where "
                                  "case_id = %s for update", (row["case_id"],)).fetchone())
        decision: dict = {"decision": body.decision, "by": executive_id,
                          "at": now.astimezone(UTC).isoformat().replace("+00:00", "Z")}
        status = {"approve": "APPROVED", "reject": "REJECTED", "ask": "INFO_REQUESTED"}[body.decision]
        if body.decision == "approve":
            decision.update(_approve(conn, case, row, body, executive_id, now))
        elif body.decision == "reject":
            if body.reason not in REJECT_REASONS:
                raise Refused(422, f"a rejection needs one of the reasons: {', '.join(REJECT_REASONS)}")
            if body.reason == "too_late_to_cancel" and case["issue_type"] != "cancellation":
                raise Refused(422, "only a cancellation can be too late to cancel")
            decision["reason"] = body.reason
        else:
            question = " ".join((body.question or "").split())
            if not 5 <= len(question) <= 300:
                raise Refused(422, "a question to the customer needs 5 to 300 characters")
            if ACCUSING.search(question):
                raise Refused(422, "a question to the customer must not suggest they are under suspicion")
            decision["question"] = question
        conn.execute("update support.tickets set status = %s, decision = %s, decided_by = %s, updated_at = %s "
                     "where ticket_id = %s", (status, Jsonb(decision), executive_id, now, ticket_id))
        add_event(conn, ticket_id, "decided", decision, executive_id, now)
        outbox(conn, "support", "ticket.updated", case["case_id"],
               {"ticket_id": ticket_id, "case_id": case["case_id"], **decision}, now)
        return {**row, "status": status, "decision": decision, "decided_by": executive_id, "updated_at": now}


def _approve(conn: Conn, case: dict, ticket: dict, body, executive_id: str, now: datetime) -> dict:
    if case["issue_type"] == "cancellation" and body.way == "cancel":
        if body.parts:
            raise Refused(422, "a cancellation names no parts: what was paid for the order goes back")
        order = conn.execute("select status from orders.orders where order_id = %s", (case["order_id"],)).fetchone()
        if order is None or order["status"] not in CANCELLABLE:
            raise Refused(409, f"order {case['order_id']} can no longer be cancelled "
                               f"({order['status'].lower() if order else 'no order'})")
        most = max(0, eligibility.paid_for_order(conn, case["order_id"]))
        parts: list[dict] = []
        remedy = "cancel"
    elif body.way == "none":
        if body.parts:
            raise Refused(422, "nothing is paid when the case is only taken up")
        return {"way": "none", "parts": [], "total_paise": 0}
    else:
        if body.way not in ("refund_to_source", "wallet_credit") or not body.parts:
            raise Refused(422, "an approval pays parts of the claim to the card or the wallet, cancels the order, or "
                               "takes the case up with nothing paid")
        allowed = {p["part"]: p for p in claimable(conn, case, ticket["handoff"])}
        parts = []
        for p in body.parts:
            most_for = allowed.get(p.part)
            if most_for is None:
                raise Refused(422, f"{p.part} is not a part of this claim that can still be paid")
            if not 0 < p.amount_paise <= most_for["max_amount_paise"]:
                raise Refused(422, f"{p.part}: at most {most_for['max_amount_paise']} paise")
            if any(x["part"] == p.part for x in parts):
                raise Refused(422, f"{p.part} is named twice")
            parts.append({"part": p.part, "name": most_for["name"], "amount_paise": p.amount_paise})
        most = sum(p["amount_paise"] for p in parts)
        if most > eligibility.paid_for_order(conn, case["order_id"]):
            raise Refused(409, "this would refund more than was paid for the order")
        remedy = body.way
    approval_id = "APR-" + uuid4().hex[:12].upper()
    conn.execute(
        "insert into actions.approvals (approval_id, case_id, remedy, max_amount_paise, approved_by, expires_at, "
        "created_at, ticket_id, parts) values (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
        (approval_id, case["case_id"], remedy, most, executive_id, now + APPROVAL_TTL, now, ticket["ticket_id"],
         Jsonb(parts)))
    return {"way": remedy, "parts": parts, "total_paise": most, "approval_id": approval_id}


# the simulated payment gateway, and the events hivemind reads


def settle_refunds(conn: Conn, now: datetime) -> list[dict]:
    """the payment gateway confirms every refund support made that is still on its way to a card or bank (the
    made-up world's 3-5 days, at once): each is completed and its event written. the generated history stays as it
    was made."""
    settled = []
    with conn.transaction():
        rows = conn.execute("update refunds_wallet.refunds set status = 'COMPLETED' where destination = 'source' "
                            "and status = 'INITIATED' and idempotency_key is not null "
                            "returning refund_id, order_id, case_id, amount_paise").fetchall()
        for r in sorted(rows, key=lambda r: r["refund_id"]):
            outbox(conn, "payments", "refund.settled", r["order_id"], dict(r), now)
            settled.append(dict(r))
    return settled


def events(conn: Conn, after: int, limit: int) -> list[dict]:
    return conn.execute("select seq, id, type, subject, time, data from notifications.notifications_outbox "
                        "where seq > %s order by seq limit %s", (after, limit)).fetchall()


def ticket_view(conn: Conn, ticket_id: str) -> dict | None:
    """everything the console shows on one ticket."""
    row = conn.execute(f"select {TICKET_COLUMNS} from support.tickets where ticket_id = %s", (ticket_id,)).fetchone()
    if row is None:
        return None
    case = found(conn.execute("select c.case_id, c.customer_id, c.order_id, c.issue_type, c.state, c.created_at, "
                              "c.updated_at, k.name as customer_name from support.cases c join customer.customers k "
                              "using (customer_id) where c.case_id = %s", (row["case_id"],)).fetchone())
    history = conn.execute("select type, payload, at, by_whom from support.ticket_events where ticket_id = %s "
                           "order by seq", (ticket_id,)).fetchall()
    records = conn.execute("select decision_record_id, record ->> 'route' as route, record -> 'route_why' as "
                           "route_why, record -> 'actions' as actions, created_at from support.decision_records "
                           "where case_id = %s order by seq", (row["case_id"],)).fetchall()
    return {**row, "case": case, "events": history, "decision_records": records,
            "claimable": claimable(conn, case, row["handoff"]) if row["status"] == "OPEN" else [],
            "can_cancel": can_cancel(conn, case)}


def can_cancel(conn: Conn, case: dict) -> bool:
    """the console offers to cancel only an order the business would still cancel with a person's approval: once it
    has left the store the cancel would be refused."""
    if case["issue_type"] != "cancellation" or case["order_id"] is None:
        return False
    order = conn.execute("select status from orders.orders where order_id = %s", (case["order_id"],)).fetchone()
    return order is not None and order["status"] in CANCELLABLE


def ticket_list(conn: Conn, which: str, limit: int) -> list[dict]:
    where = "where t.status in ('OPEN', 'INFO_REQUESTED')" if which == "open" else ""
    return conn.execute(
        "select t.ticket_id, t.case_id, t.status, t.priority, t.reason, t.created_at, t.updated_at, c.issue_type, "
        "c.order_id, c.customer_id, k.name as customer_name from support.tickets t join support.cases c "
        f"using (case_id) join customer.customers k on k.customer_id = c.customer_id {where} "
        "order by (t.priority = 'high') desc, t.updated_at desc, t.ticket_id limit %s", (limit,)).fetchall()
