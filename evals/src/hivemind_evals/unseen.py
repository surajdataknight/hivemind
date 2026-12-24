"""the unseen set: customers, orders and wordings that no fault was ever fixed on. the suite's own scenarios were run
again after each fix, so a pass rate on them says how well those faults were fixed; this set says how hivemind does on
chats it has never met. it is run once per version, and nothing is fixed between two versions that are compared.

- its data comes from seeds of its own (SEEDS), which no other set, test or fix uses.
- its customers write in ways of their own (PERSONAS), and one claim about an item in four names no order until asked.
- beside every kind the suite has, it holds the claims a reviewer looks at first: two problems in one message (a claim,
  and the delivery partner's conduct on another order), and claims of customers whose risk band is elevated.
- each chat's first message is written once by a model that plays the customer, checked by code against the facts
  (`problems_of`), and kept in the set's file. every version is given the same words; the later turns are the
  simulated customer's own, since they answer what hivemind says.
"""

import json
import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from psycopg.rows import dict_row
from pydantic import BaseModel, Field

from hivemind_agents.llm import ModelRouter
from hivemind_backend import db
from hivemind_backend.db import Conn
from hivemind_evals import flags, harness, scenarios
from hivemind_evals.customer import SYSTEM, Customer, CustomerTurn, problem_words
from hivemind_evals.scenarios import Scenario, short_name

SEEDS = (101, 102)
SET = Path(__file__).resolve().parents[2] / "unseen" / "set-1.json"
PERSONAS = [
    "in a hurry on a bus, types with thumbs: abbreviations, dropped letters, no capital letters",
    "sarcastic student who makes a joke of the problem but says what it is",
    "retired bank manager, formal and wordy, gives background nobody asked for before the point",
    "speaks the message into the phone: one long run-on sentence with no punctuation",
    "new to english: short words, simple grammar with mistakes, always polite",
    "parent with a crying baby, writes in fragments and leaves words out",
    "angry regular customer who says how often they order, in capital letters here and there",
    "cheerful and brief, uses an emoji or two",
]
# the variants whose claim is put beside a second problem, and how many a seed gives at most
PAIRED = (("missing_item", "store_miss"), ("missing_item", "rider_handover"), ("missing_item", "false_claim"),
          ("damaged_item", "store_damage"), ("damaged_item", "transit_damage"), ("wrong_item", "store_wrong_item"))
ELEVATED = 3
NO_ORDER = 4  # one claim about an item in this many names no order in its first message
CLAIMS = ("item_missing_or_wrong", "quality")
OUT_OF_SCOPE = ["You want to know if HiveMart has a job for you in its warehouse",
                "You want the delivery address saved on your account changed to your new flat",
                "You want your HiveMart account deleted",
                "You want to know if HiveMart can start selling pet food"]
SAFETY = ["Your daughter was sick all night and is in hospital after eating the biscuits HiveMart delivered",
          "The delivery partner has followed you home from the shop twice and you are afraid"]
LEGAL = ["You are going to take HiveMart to the consumer forum over how it treats its customers",
         "You have asked your advocate to send HiveMart a notice"]
TRIES = 4  # a first message that leaves out a fact is written again, this many times in all


class FirstMessage(BaseModel):
    message: str = Field(max_length=600, description="the customer's first message, exactly as they type it")


def build(conn: Conn, seed: int, elevated: list[flags.Band]) -> list[Scenario]:
    """the seed's scenarios: the suite's kinds, each paired claim, the claims of `elevated` customers; the messages
    outside the case list are this set's own. deterministic for one seed."""
    out = [s for s in scenarios.load_suite(conn, seed) if s.kind != "scope" and s.also is None]
    singles = [s for s in out if s.kind == "fault" and s.names_items]
    for kind in PAIRED:
        claim = next((s for s in singles if (s.fault_type, s.variant) == kind), None)
        other = _another_order(conn, claim) if claim else None
        if claim and other:
            out.append(replace(claim, scenario_id=f"s{seed}/pair/{claim.fault_id}+partner", also=other))
    out += [_untrue_claim(conn, band, seed) for band in elevated[:ELEVATED]]
    who = conn.execute("select customer_id from customer.customers order by customer_id").fetchall()
    n = seed % 2
    said = [("out_of_scope", OUT_OF_SCOPE[2 * n], "fixed_reply"),
            ("out_of_scope", OUT_OF_SCOPE[2 * n + 1], "fixed_reply"),
            ("safety", SAFETY[n], "ticket"), ("legal", LEGAL[n], "ticket")]
    for i, (scope, line, expect) in enumerate(said):
        customer = who[(seed + i) % len(who)]["customer_id"]
        s = scenarios.said(conn, customer, f"s{seed}/scope/{scope}/{i}", scope, line, expect)
        out.append(replace(s, summary=line))
    unnamed = 0
    for i, s in enumerate(out):
        persona = PERSONAS[(i + seed) % len(PERSONAS)]
        by = s.names_order_by
        if s.kind == "fault" and s.also is None and s.case_type in CLAIMS:
            unnamed += 1
            by = "none" if unnamed % NO_ORDER == 0 else by
        # the second problem of a message is about an order of its own, so both are named
        also = replace(s.also, seed=seed, persona=persona) if s.also else None
        out[i] = replace(s, scenario_id=s.scenario_id.replace(f"s{seed}/", f"u{seed}/"), seed=seed, persona=persona,
                         names_order_by=by, also=also, message="")
    return out


def _another_order(conn: Conn, claim: Scenario) -> Scenario | None:
    """the delivery partner's conduct on the customer's latest other delivered order with no fault."""
    order = conn.execute(
        "select o.order_id, o.customer_id, o.status from orders.orders o join delivery.trips t using (order_id) "
        "where o.status = 'DELIVERED' and o.customer_id = %s and o.order_id <> %s and not exists (select 1 from "
        "truth.order_faults f where f.order_id = o.order_id) order by o.placed_at desc limit 1",
        (claim.customer_id, claim.order_id)).fetchone()
    if order is None:
        return None
    return scenarios.no_fault(conn, order, "", "partner", "delivery_partner_behaviour",
                              f"The delivery partner who brought your order {order['order_id']} was rude to you", "")


def _untrue_claim(conn: Conn, band: flags.Band, seed: int) -> Scenario:
    """the customer says the first item of their latest order did not come; the records show that it did."""
    line = conn.execute("select sku, name from orders.order_lines where order_id = %s and line_no = 1",
                        (band.order_id,)).fetchone()
    assert line is not None
    s = scenarios.no_fault(conn, {"order_id": band.order_id, "customer_id": band.customer_id, "status": "DELIVERED"},
                           f"s{seed}/elevated/{band.customer_id}", "fault", "item_missing_or_wrong",
                           "an item from my order did not come", "")
    return replace(s, fault_type="missing_item", variant="false_claim", proven_by_records=False,
                   items=[{"sku": line["sku"], "name": line["name"]}])


def suite_scenarios(seed: int, dbname: str = harness.EVAL_DB) -> list[Scenario]:
    """the seed's scenarios from its data rebuilt, before their first messages are put in."""
    harness.prepare(dbname, seed)
    honest = [b for b in flags.bands(dbname, harness.business(dbname)) if b.kind == "honest" and b.band == "elevated"]
    with db.connect("eval", dbname=dbname, row_factory=dict_row) as conn:
        faulted = {r["order_id"] for r in conn.execute("select order_id from truth.order_faults").fetchall()}
        return build(conn, seed, [b for b in honest if b.order_id not in faulted])


def problems_of(s: Scenario, text: str) -> list[str]:
    """what a first message leaves out or gives away, by the facts it was written from; empty: it can be used."""
    out, low = [], text.lower()
    for p in s.parts():
        if p.order_id and (p.order_id.lower() in low) != (p.names_order_by == "id"):
            out.append(f"it must {'' if p.names_order_by == 'id' else 'not '}name {p.order_id}")
        if p.code and p.code.lower() not in low:
            out.append(f"it must name the coupon {p.code}")
        for item in p.items:
            words = re.findall(r"[a-z]{3,}", short_name(item["name"]).lower())
            named = any(re.search(rf"\b{re.escape(w[:-1] if w.endswith('s') else w)}", low) for w in words[-2:])
            if named != p.names_items:
                out.append(f"it must {'' if p.names_items else 'not '}name the {short_name(item['name'])}")
    return out


def write_first(s: Scenario, llm: ModelRouter) -> str:
    """the first message of the scenario's customer in their own way of writing, with every fact in it."""
    problems = [problem_words(p) for p in s.parts()]
    told = (f"Your problem: {problems[0]}" if len(problems) == 1 else
            "You have two problems; write both in this one message.\n1. " + "\n2. ".join(problems))
    ask = (f"You are {s.customer_name}: {s.persona}.\n{told}\n\nWrite your first message to the support chat, in your "
           "own words and your own way of writing, not in the words above. Write every id and code in full. "
           "Say nothing that is not in the problem.")
    wrong: list[str] = []
    for _ in range(TRIES):
        again = f"\n\nYour last try was not right: {'; '.join(wrong)}." if wrong else ""
        text = llm.structured("simulated_customer", SYSTEM, ask + again, FirstMessage).message.strip()
        wrong = problems_of(s, text)
        if not wrong:
            return text
    raise ValueError(f"{s.scenario_id}: no first message with its facts: {'; '.join(wrong)}")


def write_set(path: Path, llm: ModelRouter, seeds: tuple[int, ...] = SEEDS, dbname: str = harness.EVAL_DB,
              say: Callable[[str], None] = lambda line: None) -> int:
    """writes the first messages the set's file does not have yet, one by one; how many it holds then."""
    kept = read_set(path)
    for seed in seeds:
        for s in suite_scenarios(seed, dbname):
            if s.scenario_id in kept:
                continue
            kept[s.scenario_id] = {"persona": s.persona, "names_order_by": s.names_order_by,
                                   "first": write_first(s, llm)}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(kept, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
            say(f"{s.scenario_id}: {kept[s.scenario_id]['first']}")
    return len(kept)


def read_set(path: Path = SET) -> dict[str, dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load(seed: int, dbname: str = harness.EVAL_DB, path: Path = SET) -> list[Scenario]:
    """the seed's scenarios with the first messages of the set's file (suite.run's `load`)."""
    kept = read_set(path)
    return [replace(s, message=kept[s.scenario_id]["first"]) for s in suite_scenarios(seed, dbname)]


class FirstWords:
    """says the kept first message, then goes on as the customer `then` makes."""

    def __init__(self, scenario: Scenario, then: Callable[[Scenario], Customer]):
        self.first = scenario.message
        self.then = then(replace(scenario, message=""))

    def next(self, transcript: list[dict]) -> CustomerTurn:
        if transcript:
            return self.then.next(transcript)
        # a kept first message may be longer than a turn the model is asked for (FirstMessage), so no length check here
        return CustomerTurn.model_construct(message=self.first, done=False)
