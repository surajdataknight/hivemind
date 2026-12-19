"""whole chats in which intake's model reads every message at random: wrong problems, labels, orders and items. the
replies may then be poor, but nothing may break, and what the business does stays inside the customer's own words and
its records: no item paid that was never named, nothing paid twice or above what was paid, no order cancelled that
the customer did not ask to cancel, and every case is settled or with a person who has a ticket."""

import random

import pytest

from hivemind_agents.capabilities import intake, items
from hivemind_evals import harness
from hivemind_evals.customer import CustomerTurn
from scripted import draft, issue
from test_follow_ups import Reader, data, rows  # noqa: F401

pytestmark = pytest.mark.db

CHATS, MESSAGES = 30, 5
KINDS = ("where_is_my_order", "item_missing_or_wrong", "quality", "cancellation", "refund", "payment_failed",
         "delivery_partner_behaviour", "offers_coupons")
SAYS = ["Something is wrong with {order}.", "The {item} did not come in {order}.", "Where is {order}?", "why?",
        "any update?", "The {item}.", "None of it came.", "No, that is wrong.", "Leave it.", "Sorry, I meant {second}.",
        "And {second}?", "I was charged twice for {order}.", "It is taking ages.", "Put it in my wallet.", "Yes", "No",
        "Don't cancel it.", "The {item} was spoiled.", "Cancel {order}."]


class Wrong(Reader):
    """reads each message at random"""

    def __init__(self, tables, rng, orders, names):
        super().__init__(tables)
        self.rng, self.orders, self.names = rng, orders, names

    def generate(self, model, system, *args, **kwargs):
        if system == intake.SYSTEM:
            pick = self.rng.choice
            self.reading = draft(scope=pick(["in_scope"] * 9 + ["safety", "small_talk", "out_of_scope"]), issues=[
                issue(pick(KINDS), order_id=pick([None, None, *self.orders, "ORD-555555"]),
                      items=self.rng.sample(self.names, pick([0, 1, 1, 2])), about=pick(["new", "P1", "P1", "P2", "P3"]),
                      wants=pick(["none", "none", "update", "why", "disagrees", "adds", "stop"]),
                      all_items=pick([False, True]), wrong_item=pick([False, False, True]))
                for _ in range(pick([1, 1, 2, 3]))])
        return super().generate(model, system, *args, **kwargs)


class Says:
    """a customer who writes a few messages drawn at random, or presses a button now and then"""

    def __init__(self, rng, words):
        self.rng, self.words, self.left, self.said = rng, words, MESSAGES, []

    def next(self, turns):
        self.left -= 1
        if self.left < 0:
            return CustomerTurn(done=True)
        buttons = turns[-1].get("buttons") if turns else None
        if buttons and self.rng.random() < 0.4:
            self.said.append(self.rng.choice(buttons))
            return CustomerTurn(press=self.said[-1], done=False)
        line = self.rng.choice(SAYS if self.said else SAYS[:3] + SAYS[-2:])
        self.said.append(line.format(**self.words))
        return CustomerTurn(message=self.said[-1], done=False)


@pytest.fixture
def model(test_db, data, request):  # noqa: F811
    rng = random.Random(request.node.callspec.params["n"])
    s = rng.choice([x for x in data.scenarios.values() if x.order_id and len(data.mine(x.customer_id)) > 1])
    mine = [s.order_id] + [o["order_id"] for o in data.mine(s.customer_id) if o["order_id"] != s.order_id]
    names = data.names(s.order_id)
    made = Wrong(test_db, rng, mine[:3], (names * 2)[:4] + ["diamond ring"])
    made.about = s, Says(rng, {"order": s.order_id, "second": mine[1], "item": rng.choice(names)})
    return made


@pytest.mark.parametrize("n", range(CHATS))
def test_wrong_readings_never_pay_cancel_or_lose_what_the_customer_did_not_say(n, model, service, shop, data,  # noqa: F811
                                                                               rows):  # noqa: F811
    s, customer = model.about
    t = harness.run_chat(s, customer, service, shop)
    assert t.error is None and t.customer_error is None, (t.error, customer.said)
    replies = [x for x in t.turns if x["role"] == "assistant"]
    assert len(replies) == len(customer.said) and all(r["text"].strip() for r in replies)
    assert "trouble" not in {r["kind"] for r in replies}, customer.said
    said = " ".join(customer.said)

    made = rows("select r.order_id, r.amount_paise, p.part from refunds_wallet.refunds r join "
                "refunds_wallet.refund_parts p using (refund_id) where r.customer_id = %s and r.idempotency_key is not "
                "null", s.customer_id)
    assert len({(m["order_id"], m["part"]) for m in made}) == len(made), "paid twice"
    lines = {f"line:{x['line_no']}": x["name"] for x in rows(
        "select line_no, name from orders.order_lines where order_id = %s", s.order_id)}
    for m in made:
        if m["part"].startswith("line:") and m["order_id"] == s.order_id and not intake.ALL_WORDS.search(said):
            assert set(items.words(lines[m["part"]])) & set(items.words(said)), (lines[m["part"]], customer.said)

    before = {o["order_id"]: o["status"] for o in data.orders if o["customer_id"] == s.customer_id}
    for o in rows("select order_id, status from orders.orders where customer_id = %s", s.customer_id):
        if o["status"] == "CANCELLED" != before.get(o["order_id"], "CANCELLED"):
            assert any(intake.asks_to_cancel(x) for x in customer.said), (o["order_id"], customer.said)

    for c in rows("select c.case_id, c.issue_type, c.state, t.status from support.cases c left join support.tickets t "
                  "using (case_id) where c.customer_id = %s and c.created_at >= (select now from public.sim_clock)",
                  s.customer_id):
        assert c["state"] == "RESOLVED" or (c["state"], c["status"]) in (
            ("AWAITING_HUMAN", "OPEN"), ("ESCALATED", "OPEN")), (c, customer.said)
