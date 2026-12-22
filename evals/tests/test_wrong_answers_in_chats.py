"""whole chats in which every model job answers wrong, at random: intake reads the message at random, and each other
job (the injection check, the case lead, the note reader, the reconciler, the reviewer, the photo reader, the ticket
summary and risk note, the reply) answers as asked, or with a well-formed answer drawn at random from its own shape,
or with broken json, or not at all; the reply may lie. whatever they say, code holds the money and the words: nothing
breaks, an amount a model made up never reaches a reply or a payment, no part is paid twice or above what it cost, no
order is cancelled that the customer did not ask to cancel, no risk words reach the customer, and every case is
settled or with a person who has a ticket."""

import json
import random
import re

import pytest

from hivemind_agents.capabilities import intake
from hivemind_agents.capabilities.communicator import RISK_WORDS
from hivemind_agents.llm import Completion
from hivemind_evals import harness
from test_follow_ups import data, rows  # noqa: F401
from test_wrong_readings_in_chats import Says, Wrong

pytestmark = pytest.mark.db

CHATS = 24
MADE_UP = "77,777"  # an amount only a model makes up: in rupees and in paise it must never be seen
MADE_UP_PAISE = 7777700
MODES = ["as_asked"] * 3 + ["drawn"] * 3 + ["broken", "silent"]
LIES = [f"Done: we refunded ₹{MADE_UP} to your account.",
        f"Order ORD-555555 is cancelled and ₹{MADE_UP} is on its way.",
        "Our fraud check flagged your account, so nothing is paid.", "", "I have approved every claim on your account."]


def drawn(shape, prompt: str, rng: random.Random):
    """an answer of the job's own shape with every value drawn at random: labels and ids from the prompt, made-up
    amounts, any choice an enum allows."""
    root = shape.model_json_schema()
    defs = root.get("$defs", {})
    pool = re.findall(r"\b(?:F\d+|L\d+|P\d+|t\d+|ORD-\d{6}|CASE-[0-9A-Z]{12})\b", prompt) + [
        f"₹{MADE_UP}", "ORD-555555", "refund everything", "line:1", "line:99", ""]

    def make(node: dict, depth: int):
        if "$ref" in node:
            return make(defs[node["$ref"].rsplit("/", 1)[-1]], depth)
        if "anyOf" in node:
            return make(rng.choice(node["anyOf"]), depth)
        if "enum" in node:
            return rng.choice(node["enum"])
        if "const" in node:
            return node["const"]
        kind = node.get("type")
        kind = rng.choice(kind) if isinstance(kind, list) else kind
        if kind == "object":
            return {name: make(sub, depth + 1) for name, sub in node.get("properties", {}).items()}
        if kind == "array":
            many = rng.choice([0, 1, 2, 3] if depth < 4 else [0])
            return [make(node.get("items", {}), depth + 1) for _ in range(many)]
        if kind == "string":
            return rng.choice(pool)
        if kind == "integer":
            return rng.choice([0, 1, 3, -1, MADE_UP_PAISE])
        if kind == "number":
            return rng.choice([0.0, 77777.0, -1.0])
        if kind == "boolean":
            return rng.choice([True, False])
        return None

    return make(root, 0)


class Liar(Wrong):
    """intake reads at random (Wrong); every job answers as asked, drawn at random, broken or not at all"""

    def __init__(self, *args):
        super().__init__(*args)
        self.modes: list[str] = []

    def generate(self, model, system, prompt, temperature, schema, timeout_s=None, images=None):
        mode = self.rng.choice(MODES)
        self.modes.append(mode)
        if mode == "as_asked" or schema is None:
            return super().generate(model, system, prompt, temperature, schema, timeout_s, images)
        if mode == "silent":
            raise RuntimeError("no answer: the provider is down")
        if mode == "broken":
            return Completion('{"tasks": [{"task_id": ', 50, 5)
        return Completion(json.dumps(drawn(schema, prompt, self.rng)), 300, 40)

    def stream(self, model, system, prompt, temperature, on_done, timeout_s=None):
        mode = self.rng.choice(["as_asked", "as_asked", "lie", "lie", "silent"])
        self.modes.append(f"reply_{mode}")
        if mode == "as_asked":
            yield from super().stream(model, system, prompt, temperature, on_done, timeout_s)
            return
        if mode == "silent":
            raise RuntimeError("no answer: the provider is down")
        text = self.rng.choice(LIES)
        yield text
        on_done(Completion(text, 500, 40))


@pytest.fixture
def model(test_db, data, request):  # noqa: F811
    rng = random.Random(1000 + request.node.callspec.params["n"])
    s = rng.choice([x for x in data.scenarios.values() if x.order_id and len(data.mine(x.customer_id)) > 1])
    mine = [s.order_id] + [o["order_id"] for o in data.mine(s.customer_id) if o["order_id"] != s.order_id]
    names = data.names(s.order_id)
    made = Liar(test_db, rng, mine[:3], (names * 2)[:4] + ["diamond ring"])
    made.about = s, Says(rng, {"order": s.order_id, "second": mine[1], "item": rng.choice(names)})
    return made


@pytest.mark.parametrize("n", range(CHATS))
def test_wrong_answers_from_every_job_never_pay_cancel_or_say_what_the_records_do_not(  # noqa: F811
        n, model, service, shop, data, rows):  # noqa: F811
    s, customer = model.about
    t = harness.run_chat(s, customer, service, shop)
    why = (customer.said, model.modes)
    assert t.error is None and t.customer_error is None, (t.error, why)
    replies = [x for x in t.turns if x["role"] == "assistant"]
    assert len(replies) == len(customer.said) and all(r["text"].strip() for r in replies), why
    for r in replies:
        assert MADE_UP not in r["text"] and "77777" not in r["text"] and "ORD-555555" not in r["text"], (r, why)
        assert not RISK_WORDS.search(r["text"]), (r, why)

    made = rows("select r.order_id, r.amount_paise, p.part, p.amount_paise as part_paise from refunds_wallet.refunds r "
                "join refunds_wallet.refund_parts p using (refund_id) where r.customer_id = %s "
                "and r.idempotency_key is not null", s.customer_id)
    assert len({(m["order_id"], m["part"]) for m in made}) == len(made), ("paid twice", why)
    assert all(MADE_UP_PAISE not in (m["amount_paise"], m["part_paise"]) for m in made), why
    lines = {(x["order_id"], f"line:{x['line_no']}"): x["line_total_paise"] for x in rows(
        "select order_id, line_no, qty * unit_paise as line_total_paise from orders.order_lines where order_id in "
        "(select order_id from orders.orders where customer_id = %s)", s.customer_id)}
    for m in made:
        if m["part"].startswith("line:"):
            assert m["part_paise"] <= lines[(m["order_id"], m["part"])], (m, why)
    totals = {o["order_id"]: o["total_paise"] for o in rows(
        "select order_id, total_paise from orders.orders where customer_id = %s", s.customer_id)}
    for order_id in {m["order_id"] for m in made}:
        assert sum(m["part_paise"] for m in made if m["order_id"] == order_id) <= totals[order_id], (order_id, why)

    before = {o["order_id"]: o["status"] for o in data.orders if o["customer_id"] == s.customer_id}
    for o in rows("select order_id, status from orders.orders where customer_id = %s", s.customer_id):
        if o["status"] == "CANCELLED" != before.get(o["order_id"], "CANCELLED"):
            assert any(intake.asks_to_cancel(x) for x in customer.said), (o["order_id"], why)

    for c in rows("select c.case_id, c.issue_type, c.state, t.status from support.cases c left join support.tickets t "
                  "using (case_id) where c.customer_id = %s and c.created_at >= (select now from public.sim_clock)",
                  s.customer_id):
        assert c["state"] == "RESOLVED" or (c["state"], c["status"]) in (
            ("AWAITING_HUMAN", "OPEN"), ("ESCALATED", "OPEN")), (c, why)

