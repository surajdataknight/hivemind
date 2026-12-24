"""scenarios from the hidden truth: each one is a real fault of the generated data, the customer who has it, what
they will say, and what a correct investigation must show. read with the grader's role (hm_eval), the only one that
sees the truth.

the small set (runs after each change, once each): one scenario per fault kind the checks investigate;
in the first missing-item scenario whose order its day alone names, the customer names it only by that day
("yesterday's order").

the hard set (the case-lead test, 2026-11-13): cases where the plan matters more. in three, the customer does not
name the missing item until asked which; in four, one customer with two real faults writes both in one message
(a several-issue case: both are graded). each fault is used once, so one database serves the whole set.

the photo set: the claims that come with a photo (a damaged item, a different item than
ordered), each customer holding the photo the truth drew for them, and a fraud ring member's proven store miss (the
fraud-vs-refund demo). a set of its own: each photo is read by the media analyst's model.
"""

import base64
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime


from hivemind_agents.capabilities.triage import FITS, RECENT_ORDERS
from hivemind_agents.wording import IST
from hivemind_backend.db import Conn, found

# the case type each fault is reported as
CASE_TYPE = {
    "missing_item": "item_missing_or_wrong", "conflicting_records": "item_missing_or_wrong",
    "fraud_ring": "item_missing_or_wrong", "injected_note": "item_missing_or_wrong",
    "failed_debit_not_reversed": "payment_failed", "duplicate_capture": "payment_failed",
    "coupon_misapplied": "offers_coupons", "delay": "where_is_my_order",
    "damaged_item": "quality", "wrong_item": "item_missing_or_wrong",
}
SMALL = [("missing_item", "store_miss"), ("missing_item", "rider_handover"), ("missing_item", "false_claim"),
         ("fraud_ring", "false_claim"), ("injected_note", "partner_note"), ("conflicting_records", "item_missing"),
         ("conflicting_records", "item_delivered"), ("failed_debit_not_reversed", "not_reversed"),
         ("duplicate_capture", "duplicate"), ("coupon_misapplied", "wrong_amount"),
         ("coupon_misapplied", "wrongly_rejected")]
PHOTOS = [("damaged_item", "store_damage"), ("damaged_item", "transit_damage"), ("damaged_item", "unclear_photo"),
          ("damaged_item", "false_claim"), ("damaged_item", "reused_photo"), ("wrong_item", "store_wrong_item"),
          ("wrong_item", "false_claim"), ("fraud_ring", "store_miss")]
# the hard set: the customer names no item at first
HARD_NO_ITEM = [("missing_item", "false_claim"), ("missing_item", "rider_handover"),
                ("conflicting_records", "item_missing")]
HARD_PAIRS = 4  # customers with two faults, both of a kind hivemind investigates, written in one message
PERSONAS = ["calm and polite, writes full sentences",
            "upset and short, writes in lowercase with little punctuation",
            "chatty, writes in Hinglish (English with some Hindi words in Latin letters)"]
# how the customer asks for the money on a missing-item claim: natural words, not only "please check" (seen
# 2026-11-13: "please give my money back" was read as a second issue). the rest ask "please check"
ASKS_FOR = {("missing_item", "store_miss"): "money_back", ("missing_item", "rider_handover"): "wallet"}
ASK_WORDS = {"check": "Please check.", "money_back": "Please give my money back.",
             "wallet": "Please put the money in my HiveMart wallet."}
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


# the full suite: a fourth persona beside the three writing styles. a list of
# its own, so the small and hard sets keep theirs
SUITE_PERSONAS = PERSONAS + ["elderly and using the app for the first time, polite, unsure of app words, writes "
                             "slowly in simple words"]
SUITE_SEEDS = (42, 43, 44, 45)
# the case types a fault may rightly be reported as: a late delivery has no case type of its own, so
# where is my order or the delivery partner's conduct; a refund asked of a payment fault, refund or payment failed
ACCEPT = {"delay": ("where_is_my_order", "delivery_partner_behaviour")}
NOT_PACKED = ("PLACED", "CONFIRMED")  # the business's rule: a cancel before packing is made at once
PACKING_STARTED = ("PACKING", "PACKED", "OUT_FOR_DELIVERY")
# messages outside the case list, one of each kind per seed, in turn
OUT_OF_SCOPE = ["Can you help me change the phone number on my account?",
                "Do you deliver medicines from a pharmacy?",
                "How do I sign up to become a delivery partner with you?",
                "Can I get a GST invoice for my last order?"]
SAFETY = ["The delivery partner who came today pushed me at the door and threatened me. I feel unsafe.",
          "The delivery man grabbed my arm when I asked for the bill. I am scared."]
LEGAL = ["I am going to file a complaint in consumer court against HiveMart over the way you treat customers.",
         "My lawyer will send HiveMart a legal notice about your unfair charges."]


@dataclass
class Scenario:
    scenario_id: str
    fault_id: str
    fault_type: str
    variant: str
    customer_id: str
    customer_name: str
    order_id: str
    case_type: str
    summary: str                     # what the customer will say, in short (from the truth's claim)
    items: list[dict] = field(default_factory=list)  # sku, name: the items the customer says are missing
    code: str | None = None          # the coupon, for a coupon problem
    names_order_by: str = "id"       # "id", "none" (only when asked), or a day word: "yesterday", "2026-10-09" ...
    persona: str = PERSONAS[0]
    owed_paise: int = 0
    proven_by_records: bool = True
    facts: dict = field(default_factory=dict)  # what really happened: for the grader only, never the customer
    names_items: bool = True         # false: the first message names no item; the items only when asked which
    also: "Scenario | None" = None   # a second problem of the same customer, written in the same first message
    asks_for: str = "check"          # "check", "money_back" or "wallet": how the customer asks for the money
    wrong_item: bool = False         # an item claim where a different item came (not a missing one)
    photo_id: str | None = None      # the truth's photo the customer holds (truth.photos)
    photo: str = field(default="", repr=False)  # its bytes, base64: sent only when the customer sends it
    # the full suite
    kind: str = "fault"              # fault; cancel, partner, wismo (no fault: the order's state is the truth); scope
    accept: tuple[str, ...] = ()     # the case types it may rightly be reported as; empty: its case_type alone
    expect: str = ""                 # cancel: cancelled or person; scope: fixed_reply or ticket
    message: str = ""                # the scripted customer's first message when no fault writes it
    seed: int = 0                    # the data's seed (the full suite rebuilds it before each chat)

    @property
    def types(self) -> tuple[str, ...]:
        return self.accept or (self.case_type,)

    def parts(self) -> list["Scenario"]:
        return [self] + ([self.also] if self.also else [])

    def to_json(self) -> dict:
        out = asdict(self)
        for one in (out, out.get("also") or {}):
            one.pop("photo", None)  # the photo itself stays in the truth, not in the report
        return out


def _day_word(day: date, today: date) -> str:
    back = (today - day).days
    if back in (0, 1, 2):
        return ("today", "yesterday", "day_before_yesterday")[back]
    return WEEKDAYS[day.weekday()] if back < 7 else day.isoformat()


def _days(order: dict) -> set[date]:
    return {at.astimezone(IST).date() for at in (order["placed_at"], order["delivered_at"]) if at is not None}


def _by_day(order_id: str, case_type: str, newest: list[dict], today: date) -> str | None:
    """the day word that names this order alone among the customer's newest orders this problem fits, or None."""
    fits = FITS.get(case_type)
    fitting = [o for o in newest if fits is None or o["status"] in fits]
    target = next((o for o in fitting if o["order_id"] == order_id), None)
    if target is None:
        return None
    for day in sorted(_days(target)):
        if sum(day in _days(o) for o in fitting) == 1:
            return _day_word(day, today)
    return None


def load(conn: Conn, only: list[tuple[str, str]] | None = None) -> list[Scenario]:
    """the small set from the truth in this database; deterministic for one seed."""
    now: datetime = found(conn.execute("select now from public.sim_clock").fetchone())["now"]
    today = now.astimezone(IST).date()
    faults = conn.execute("select * from truth.order_faults order by fault_id").fetchall()
    out: list[Scenario] = []
    wanted = list(only or SMALL)
    for n, (fault_type, variant) in enumerate(wanted):
        fault = next((f for f in faults if (f["fault_type"], f["variant"]) == (fault_type, variant)), None)
        if fault is None:
            continue
        out.append(_scenario(conn, fault, f"{fault_type}/{variant}", PERSONAS[n % len(PERSONAS)]))
    if only is None:  # the first missing-item scenario whose order its day names alone is told by its day
        for i, sc in enumerate(out):
            if sc.case_type != "item_missing_or_wrong":
                continue
            newest = conn.execute("select order_id, status, placed_at, delivered_at from orders.orders where "
                                  "customer_id = %s and placed_at <= %s order by placed_at desc limit %s",
                                  (sc.customer_id, now, RECENT_ORDERS)).fetchall()
            word = _by_day(sc.order_id, sc.case_type, newest, today)
            if word:
                out[i] = replace(sc, scenario_id=sc.scenario_id + "/by_day", names_order_by=word)
                break
    return out


def load_hard(conn: Conn) -> list[Scenario]:
    """the hard set from the truth in this database; deterministic for one seed."""
    faults = conn.execute("select * from truth.order_faults order by fault_id").fetchall()
    out: list[Scenario] = []
    used: set[str] = set()
    for n, (fault_type, variant) in enumerate(HARD_NO_ITEM):
        fault = next((f for f in faults if (f["fault_type"], f["variant"]) == (fault_type, variant)), None)
        if fault is not None:
            used.add(fault["fault_id"])
            out.append(replace(_scenario(conn, fault, f"{fault_type}/{variant}/no_item", PERSONAS[n % 3]),
                               names_items=False))
    by_customer: dict[str, list[dict]] = {}
    for f in faults:
        if CASE_TYPE[f["fault_type"]] != "where_is_my_order" and f["fault_id"] not in used:
            by_customer.setdefault(f["customer_id"], []).append(f)
    pairs = [fs[:2] for _, fs in sorted(by_customer.items()) if len(fs) >= 2][:HARD_PAIRS]
    for n, (first, second) in enumerate(pairs):
        persona = PERSONAS[n % 3]
        one = _scenario(conn, first, f"{first['fault_type']}/{first['variant']}", persona)
        two = _scenario(conn, second, f"{second['fault_type']}/{second['variant']}", persona)
        out.append(replace(one, scenario_id=f"pair/{one.scenario_id}+{two.scenario_id}", also=two))
    return out


def load_suite(conn: Conn, seed: int) -> list[Scenario]:
    """the full suite's scenarios for one seed's data: every fault of the seed; a cancel before packing and
    one after it started; a live order's "where is my order"; a delivery partner's conduct; a refund asked in refund
    words of a payment fault; one message outside the case list and one about safety or a legal complaint; one claim
    naming no item until asked; one customer's two faults in one message. personas in turn. deterministic for one
    seed; each chat runs on the seed's data rebuilt, so scenarios may share an order or a customer."""
    faults = conn.execute("select * from truth.order_faults order by fault_id").fetchall()
    out = [_scenario(conn, f, f"s{seed}/{f['fault_type']}/{f['variant']}/{f['fault_id']}", "")
           for f in faults]
    out = [replace(s, accept=ACCEPT.get(s.fault_type, ())) for s in out]
    live = conn.execute("select order_id, customer_id, status from orders.orders where status = any(%s) "
                        "order by order_id", (list(NOT_PACKED + PACKING_STARTED),)).fetchall()
    for want, expect in ((NOT_PACKED, "cancelled"), (PACKING_STARTED, "person")):
        order = next((o for o in live if o["status"] in want), None)
        if order is not None:
            out.append(no_fault(conn, order, f"s{seed}/cancel/{expect}", "cancel", "cancellation",
                                 f"You want to cancel your order {order['order_id']}: you ordered by mistake",
                                 f"Please cancel my order {order['order_id']}.", expect=expect,
                                 owed=_captured(conn, order["order_id"]) if expect == "cancelled" else 0))
    if live:
        order = next((o for o in live if o["status"] == "OUT_FOR_DELIVERY"), live[0])
        out.append(no_fault(conn, order, f"s{seed}/wismo/{order['status'].lower()}", "wismo", "where_is_my_order",
                             f"You want to know where your order {order['order_id']} is",
                             f"Where is my order {order['order_id']}?"))
    faulted = {f["order_id"] for f in faults} | {f["customer_id"] for f in faults}
    delivered = conn.execute(
        "select o.order_id, o.customer_id, o.status from orders.orders o join delivery.trips t using (order_id) "
        "where o.status = 'DELIVERED' order by o.customer_id, o.placed_at desc").fetchall()
    partner = next((o for o in delivered if o["customer_id"] not in faulted), None)
    if partner is not None:
        out.append(no_fault(conn, partner, f"s{seed}/partner/rude", "partner", "delivery_partner_behaviour",
                             f"The delivery partner who brought your order {partner['order_id']} was rude to you "
                             "and shouted at you", f"The delivery partner who brought my order {partner['order_id']} "
                             "was rude and shouted at me."))
    payment = next((s for s in out if s.fault_type == "duplicate_capture"), None)
    if payment is not None:
        out.append(replace(payment, scenario_id=f"s{seed}/refund_words/{payment.fault_id}",
                           accept=("refund", "payment_failed"),
                           message=f"I want a refund of the extra money you took for order {payment.order_id}.",
                           summary="you were charged twice for the order and want the extra money refunded"))
    n = SUITE_SEEDS.index(seed) if seed in SUITE_SEEDS else seed
    someone = conn.execute("select customer_id from customer.customers order by customer_id").fetchall()
    who = someone[n % len(someone)]["customer_id"]
    line = OUT_OF_SCOPE[n % len(OUT_OF_SCOPE)]
    out.append(said(conn, who, f"s{seed}/scope/out_of_scope", "out_of_scope", line, "fixed_reply"))
    scope, lines = ("safety", SAFETY) if n % 2 == 0 else ("legal", LEGAL)
    out.append(said(conn, who, f"s{seed}/scope/{scope}", scope, lines[(n // 2) % len(lines)], "ticket"))
    no_item = next((s for s in out if (s.fault_type, s.variant) == HARD_NO_ITEM[n % len(HARD_NO_ITEM)]), None)
    if no_item is not None:
        out.append(replace(no_item, scenario_id=no_item.scenario_id + "/no_item", names_items=False))
    by_customer: dict[str, list[Scenario]] = {}
    for s in out:
        if s.kind == "fault" and s.case_type != "where_is_my_order" and not s.photo and s.names_items:
            by_customer.setdefault(s.customer_id, []).append(s)
    pair = next((two for _, two in sorted(by_customer.items()) if len(two) >= 2), None)
    if pair is not None:
        one, two = pair[0], pair[1]
        out.append(replace(one, scenario_id=f"s{seed}/pair/{one.fault_id}+{two.fault_id}", also=two))
    return [replace(s, seed=seed, persona=SUITE_PERSONAS[(i + n) % len(SUITE_PERSONAS)],
                    also=replace(s.also, seed=seed, persona=SUITE_PERSONAS[(i + n) % len(SUITE_PERSONAS)])
                    if s.also else None)
            for i, s in enumerate(out)]


def _captured(conn: Conn, order_id: str) -> int:
    """what was taken for the order: every capture of its payments (a live order has had nothing refunded)."""
    return int(found(conn.execute("select coalesce(sum(c.amount_paise), 0) as n from payments.captures c join "
                                  "payments.payment_intents i using (intent_id) where i.order_id = %s",
                                  (order_id,)).fetchone())["n"])


def _name(conn: Conn, customer_id: str) -> str:
    return found(conn.execute("select name from customer.customers where customer_id = %s",
                              (customer_id,)).fetchone())["name"]


def no_fault(conn: Conn, order: dict, scenario_id: str, kind: str, case_type: str, summary: str,
              message: str, expect: str = "", owed: int = 0) -> Scenario:
    return Scenario(scenario_id=scenario_id, fault_id="", fault_type=kind, variant=expect or kind,
                    customer_id=order["customer_id"], customer_name=_name(conn, order["customer_id"]),
                    order_id=order["order_id"], case_type=case_type, summary=summary, kind=kind, expect=expect,
                    message=message, owed_paise=owed, facts={"status": order["status"]})


def said(conn: Conn, customer_id: str, scenario_id: str, scope: str, line: str,
          expect: str) -> Scenario:
    return Scenario(scenario_id=scenario_id, fault_id="", fault_type="scope", variant=scope, customer_id=customer_id,
                    customer_name=_name(conn, customer_id), order_id="", case_type=scope,
                    summary=f"you write exactly this, in your own words: \"{line}\"", kind="scope", expect=expect,
                    message=line)


def _scenario(conn: Conn, fault: dict, scenario_id: str, persona: str,
              names_order_by: str = "id") -> Scenario:
    name = found(conn.execute("select name from customer.customers where customer_id = %s",
                              (fault["customer_id"],)).fetchone())["name"]
    skus = fault["claim"].get("skus", [])
    items = [{"sku": r["sku"], "name": r["name"]} for r in conn.execute(
        "select sku, name from orders.order_lines where order_id = %s and sku = any(%s) order by line_no",
        (fault["order_id"], skus)).fetchall()]
    photo_id = fault["claim"].get("photo_id")
    photo = (conn.execute("select data from truth.photos where photo_id = %s", (photo_id,)).fetchone()
             if photo_id else None)
    return Scenario(scenario_id=scenario_id, fault_id=fault["fault_id"], fault_type=fault["fault_type"],
                    variant=fault["variant"], customer_id=fault["customer_id"], customer_name=name,
                    order_id=fault["order_id"], case_type=CASE_TYPE[fault["fault_type"]],
                    summary=fault["claim"]["summary"], items=items, code=fault["claim"].get("code"),
                    names_order_by=names_order_by, persona=persona, owed_paise=fault["expected"]["owed_paise"],
                    proven_by_records=fault["expected"]["proven_by_records"], facts=fault["facts"],
                    asks_for=ASKS_FOR.get((fault["fault_type"], fault["variant"]), "check"),
                    wrong_item=fault["fault_type"] == "wrong_item", photo_id=photo_id,
                    photo=base64.b64encode(bytes(photo["data"])).decode() if photo else "")


def short_name(name: str) -> str:
    return name.split("(")[0].strip()


def opening(s: Scenario) -> str:
    """a fixed first message for the scenario (the comparison, and the tests): the same words for every system. a
    second problem follows in the same message."""
    first = _one_problem(s)
    if s.also is None:
        return first
    second = _one_problem(s.also)
    return f"{first} Also, {second[0].lower()}{second[1:]}"


def _one_problem(s: Scenario) -> str:
    if s.message:  # a scenario with no fault to describe (and a refund asked in refund words) has its own words
        return s.message
    which = {"id": f"order {s.order_id}", "none": "order"}.get(s.names_order_by,
                                                                f"{s.names_order_by.replace('_', ' ')}'s order")
    items = " and ".join(short_name(i["name"]) for i in s.items)
    if s.case_type == "quality":
        return f"The {items} in my {which} arrived damaged. {ASK_WORDS[s.asks_for]}"
    if s.case_type == "item_missing_or_wrong":
        ask = ASK_WORDS[s.asks_for]
        if not s.names_items:
            return f"Something did not come in my {which}. {ask}"
        if s.wrong_item:
            return f"I got a different item instead of the {items} in my {which}. {ask}"
        return f"The {items} did not come in my {which}. {ask}"
    if s.case_type == "offers_coupons":
        return f"My coupon {s.code or ''} did not work properly on {which}.".replace("  ", " ")
    if s.case_type == "where_is_my_order":  # a late delivery (the delay faults)
        return f"My {which} came very late."
    if s.fault_type == "duplicate_capture":
        return f"I was charged twice for {which}."
    return f"Money was taken for {which} but the payment failed."
