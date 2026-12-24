"""what a person decided reaches the customer, whatever call to the business fails on the way: the sweep carries the
decision out again, the money moves once, the customer is told once and the ticket is closed.

before, a business that went down while a decision was carried out left it for good: the customer heard nothing, some
were paid and never told, and the ticket could not be decided again."""

from datetime import timedelta

import pytest

from hivemind_agents import replies, ticket_graph
from hivemind_agents.backend_client import BackendError
from hivemind_agents.relay import Relay
from hivemind_agents.sweep import Sweep
from hivemind_backend import db
from scripted import draft, issue
from test_tickets_in_the_graph import case_state, decide, later, ring_claim, ticket_of

pytestmark = [pytest.mark.db]


class GoesDown:
    """the business, down from the nth call that carries out a decision until `up` is called. `lost`: that call is
    done, and only its answer is lost. `only`: just the calls to this path fail."""

    def __init__(self, http, at: int = 0, lost: bool = False, only: str | None = None):
        self.http, self.at, self.lost, self.only = http, at, lost, only
        self.calls, self.down = 0, False

    def request(self, method, path, **kwargs):
        if not path.startswith("/v1/events") and self.at is not None:
            hit = self.only is None or path.endswith(self.only)
            if hit and self.calls == self.at:
                self.down = True
                if self.lost:
                    self.http.request(method, path, **kwargs)
            self.calls += hit
        if self.down and (self.only is None or path.endswith(self.only)):
            raise ConnectionError("the business is down")
        return self.http.request(method, path, **kwargs)

    def up(self) -> None:
        self.at, self.down = None, False


def cancel_claim(chat_as, data, model):
    order = data.live_order("PACKED")
    model.intakes.append(draft(issues=[issue("cancellation", order_id=order["order_id"])]))
    chat = chat_as(order["customer_id"])
    return chat, chat.say(f"Please cancel my order {order['order_id']}")


def decided(name: str, chat_as, data, model, rows, backend_http):
    """a case a person has just decided: its chat, its id and the last message before the decision is carried."""
    if name == "cancel":
        chat, done = cancel_claim(chat_as, data, model)
        body = {"decision": "approve", "way": "cancel"}
    else:
        chat, done, _, line = ring_claim(chat_as, data, model)
        parts = [{"part": f"line:{line['line_no']}", "amount_paise": line["qty"] * line["unit_paise"]}]
        body = {"wallet": {"decision": "approve", "way": "wallet_credit", "parts": parts},
                "source": {"decision": "approve", "way": "refund_to_source", "parts": parts},
                "taken up": {"decision": "approve", "way": "none"},
                "reject": {"decision": "reject", "reason": "records_show_it_arrived"},
                "ask": {"decision": "ask", "question": "Was the outer bag sealed when it came?"}}[name]
    case_id = done["message"]["case_id"]
    decide(backend_http, ticket_of(rows, case_id)["ticket_id"], body)
    return chat, case_id, chat.stored()[-1]["seq"]


TOLD = {"wallet": "person_refunded", "source": "person_refunded", "cancel": "person_cancelled",
        "taken up": "person_took_it_up", "reject": "person_rejected", "ask": "person_asks"}


def check(name: str, chat, case_id: str, seen: int, rows, service) -> None:
    assert [m["kind"] for m in later(chat, seen)] == [TOLD[name]]
    refunds = rows("select destination from refunds_wallet.refunds where case_id = %s", case_id)
    assert [r["destination"] for r in refunds] == {"wallet": ["wallet"], "source": ["source"],
                                                   "cancel": ["source"]}.get(name, [])
    ticket = ticket_of(rows, case_id)
    if name == "ask":
        assert (case_state(rows, case_id), ticket["status"]) == ("AWAITING_CUSTOMER", "INFO_REQUESTED")
        assert service.deps.tickets.waiting(case_id) is not None
    else:
        assert (case_state(rows, case_id), ticket["status"]) == ("RESOLVED", "CLOSED")
    kept = [r["record"].get("outcome") for r in rows("select record from support.decision_records where case_id = %s "
                                                 "order by seq", case_id)]
    assert kept.count("rejected_by_person") == (name == "reject")
    assert kept.count("taken_up_by_person") == (name == "taken up")
    assert service.deps.tickets.cut_off() == []


def carried_after(business, service) -> None:
    """the relay meets the fault, one sweep still finds the business down, then it is back."""
    service.deps.tickets.ctx.http = business
    relay, sweep = Relay(service.deps.tickets), Sweep(service, older_than=timedelta(0))
    with pytest.raises(BackendError):
        relay.poll_once()
    assert sweep.sweep_once()["carried_on"] == 0
    business.up()
    while relay.poll_once():
        pass
    sweep.sweep_once()
    sweep.sweep_once()


CALLS = {"wallet": 4, "source": 4, "cancel": 4, "taken up": 4, "reject": 4, "ask": 1}  # move, act, move, close


@pytest.mark.l7
@pytest.mark.parametrize("lost", [False, True], ids=["never arrived", "answer lost"])
@pytest.mark.parametrize("name, at", [(name, at) for name, calls in CALLS.items() for at in range(calls)])
def test_a_decision_survives_the_business_going_down_at_any_call(name, at, lost, chat_as, data, model, rows, service,
                                                                 backend_http):
    chat, case_id, seen = decided(name, chat_as, data, model, rows, backend_http)
    carried_after(GoesDown(backend_http, at, lost), service)
    check(name, chat, case_id, seen, rows, service)


def test_a_decision_makes_as_many_calls_as_the_test_above_breaks(chat_as, data, model, rows, service, backend_http):
    chat, case_id, seen = decided("wallet", chat_as, data, model, rows, backend_http)
    business = service.deps.tickets.ctx.http = GoesDown(backend_http, at=99)
    Relay(service.deps.tickets).poll_once()
    assert business.calls == CALLS["wallet"]
    check("wallet", chat, case_id, seen, rows, service)


@pytest.mark.parametrize("name, at, lost", [("wallet", 1, True), ("reject", 0, False), ("ask", 0, False)],
                         ids=["paid, the answer lost", "rejected", "a question"])
def test_a_decision_is_carried_out_once_the_business_is_back(name, at, lost, chat_as, data, model, rows, service,
                                                             backend_http):
    chat, case_id, seen = decided(name, chat_as, data, model, rows, backend_http)
    carried_after(GoesDown(backend_http, at, lost), service)
    check(name, chat, case_id, seen, rows, service)


@pytest.mark.parametrize("name", ["wallet", "reject"])
def test_a_message_meanwhile_is_told_it_is_in_hand_and_changes_nothing(name, chat_as, data, model, rows, service,
                                                                       backend_http):
    chat, case_id, seen = decided(name, chat_as, data, model, rows, backend_http)
    business = service.deps.tickets.ctx.http = GoesDown(backend_http, at=1)
    with pytest.raises(BackendError):
        Relay(service.deps.tickets).poll_once()
    fault = data.fault("fraud_ring", "false_claim")
    model.intakes[:] = [draft(issues=[issue("item_missing_or_wrong", order_id=fault["order_id"], items=["bread"])])]
    assert chat.say("hello? the bread never came")["message"]["text"] == replies.CASE_BUSY
    business.up()
    Sweep(service, older_than=timedelta(0)).sweep_once()
    check(name, chat, case_id, chat.stored()[-2]["seq"], rows, service)


def test_an_action_with_no_answer_is_sent_again_and_only_after_a_day_goes_back_to_the_person(
        chat_as, data, model, rows, service, backend_http, monkeypatch):
    """only the payments are down. the action may be made already, so the person is not asked to approve it twice."""
    chat, case_id, seen = decided("wallet", chat_as, data, model, rows, backend_http)
    business = service.deps.tickets.ctx.http = GoesDown(backend_http, only="/wallet-credits")
    with pytest.raises(BackendError):
        Relay(service.deps.tickets).poll_once()
    assert (case_state(rows, case_id), ticket_of(rows, case_id)["status"]) == ("ACTIONING", "APPROVED")
    monkeypatch.setattr(ticket_graph, "PAY_FOR", timedelta(0))
    Sweep(service, older_than=timedelta(0)).sweep_once()
    assert (case_state(rows, case_id), ticket_of(rows, case_id)["status"]) == ("AWAITING_HUMAN", "OPEN")
    assert later(chat, seen) == [] and business.down
    assert service.deps.tickets.waiting(case_id) is not None and service.deps.tickets.cut_off() == []


@pytest.mark.parametrize("lost", [False, True], ids=["never arrived", "answer lost"])
@pytest.mark.parametrize("at", [2, 3], ids=["the case back to the person", "the ticket open again"])
def test_a_refused_action_reaches_the_person_though_the_business_goes_down_after_it(
        at, lost, chat_as, data, model, rows, service, backend_http, test_db_name):
    chat, case_id, seen = decided("wallet", chat_as, data, model, rows, backend_http)
    fault = data.fault("fraud_ring", "false_claim")
    (part,) = ticket_of(rows, case_id)["decision"]["parts"]
    with db.connect("admin", dbname=test_db_name) as conn:  # the part is refunded on another case meanwhile
        conn.execute("insert into refunds_wallet.refunds (refund_id, order_id, amount_paise, destination, status, "
                     "reason, created_at, customer_id, route, idempotency_key) select 'RF-DOWN00000001', %s, %s, "
                     "'wallet', 'COMPLETED', 'meanwhile', now, %s, 'person', 'meanwhile' from public.sim_clock",
                     (fault["order_id"], part["amount_paise"], fault["customer_id"]))
        conn.execute("insert into refunds_wallet.refund_parts (refund_id, order_id, part, amount_paise, basis) "
                     "values ('RF-DOWN00000001', %s, %s, %s, 'approved_by_person')",
                     (fault["order_id"], part["part"], part["amount_paise"]))
    carried_after(GoesDown(backend_http, at, lost), service)
    assert (case_state(rows, case_id), ticket_of(rows, case_id)["status"]) == ("AWAITING_HUMAN", "OPEN")
    assert later(chat, seen) == [] and service.deps.tickets.cut_off() == []
    assert service.deps.tickets.waiting(case_id) is not None
    assert rows("select 1 from refunds_wallet.refunds where case_id = %s", case_id) == []
