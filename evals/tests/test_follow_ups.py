"""follow-up messages: a customer who writes again in the same chat ("why was it late?", "leave it", "all of them"),
often without naming the order. intake's model is scripted to read every message right, so a failure here is
hivemind's own code: which order and case the message goes to, what is said again or asked again, what is paid.

each chat is a list of steps: what the customer writes and how a careful model reads it. None in place of a reading
says code must read the message alone: asking the model fails the chat. in a reading, `about` names a problem by the
label hivemind gives it in the prompt: P1 is the problem talked about last (the one a question is open on, if any)."""

from dataclasses import dataclass, field, replace

import pytest
from psycopg.rows import dict_row

from hivemind_agents import replies
from hivemind_agents.capabilities import intake, planner, reconciler
from hivemind_agents.relay import Relay
from hivemind_agents.wording import IST, rupees
from hivemind_backend import auth, db
from hivemind_backend.eligibility import LIMITS
from hivemind_evals import harness, scenarios
from hivemind_evals.customer import CustomerTurn
from hivemind_evals.grader import COUPON_KIND, WITH_A_PERSON, read_records, ticket_right
from hivemind_evals.scenarios import opening, short_name
from scripted import NO_EXTRA_CHECKS, ScriptedModel, careful_sheet, draft, issue, photo_reader

pytestmark = pytest.mark.db

WISMO, MISSING, QUALITY, REFUND, PAYMENT, CANCEL, COUPON, PARTNER = (
    "where_is_my_order", "item_missing_or_wrong", "quality", "refund", "payment_failed", "cancellation",
    "offers_coupons", "delivery_partner_behaviour")
PHOTO = "<sends the photo>"
NO_PHOTO = f"PRESS:{replies.NO_PHOTO_CHIP}"
TO_PERSON = "AWAITING_HUMAN"


def reads(*issues, **form) -> dict:
    return draft(issues=issues, sentiment="negative", **form)


# the chats' data


@dataclass
class Shop:
    """the generated orders, as the chats pick from them"""

    scenarios: dict
    orders: list[dict]
    lines: dict[str, list[dict]]
    today: object

    def pick(self, part: str):
        return next(s for i, s in self.scenarios.items() if part in i)

    def mine(self, customer_id: str) -> list[dict]:
        return [o for o in self.orders if o["customer_id"] == customer_id][:5]

    def names(self, order_id: str) -> list[str]:
        return [short_name(x["name"]) for x in self.lines[order_id]]

    def value(self, order_id: str, name: str) -> int:
        return next(x["qty"] * x["unit_paise"] for x in self.lines[order_id] if short_name(x["name"]) == name)

    def named_by_day(self):
        """a delivered order its day alone names, and the day's word"""
        for customer_id in sorted({o["customer_id"] for o in self.orders}):
            mine = self.mine(customer_id)
            for o in mine[1:]:
                day = scenarios._by_day(o["order_id"], REFUND, mine, self.today)
                if day and o["status"] == "DELIVERED":
                    return replace(self.pick("/delay/"), customer_id=customer_id, order_id=o["order_id"]), str(day)
        raise LookupError("no order its day alone names")

    def another(self, s, statuses=("DELIVERED",)) -> str:
        """another of the customer's newest orders"""
        return next(o["order_id"] for o in self.mine(s.customer_id)
                    if o["order_id"] != s.order_id and o["status"] in statuses)


@pytest.fixture(scope="module")
def data(test_db, test_db_name, test_seed) -> Shop:
    with db.connect("eval", dbname=test_db_name, row_factory=dict_row) as conn:
        now = conn.execute("select now from public.sim_clock").fetchone()["now"]
        lines: dict[str, list[dict]] = {}
        for r in conn.execute("select order_id, name, qty, unit_paise from orders.order_lines "
                              "order by order_id, line_no").fetchall():
            lines.setdefault(r["order_id"], []).append(r)
        return Shop({s.scenario_id: s for s in scenarios.load_suite(conn, test_seed)},
                    conn.execute("select order_id, customer_id, status, placed_at, delivered_at from orders.orders "
                                 "where placed_at <= %s order by placed_at desc", (now,)).fetchall(),
                    lines, now.astimezone(IST).date())


def item(s) -> str:
    return short_name(s.items[0]["name"])


def other(data: Shop, s) -> str:
    return next(n for n in data.names(s.order_id) if n != item(s))


# running a chat


class Reader(ScriptedModel):
    """reads each message as its step says; the case lead adds nothing, the reconciler reads the cross-checks"""

    def __init__(self, tables):
        super().__init__()
        self.reading = None
        self.unexpected: list[str] = []
        self.prompts: list[str] = []
        self.photo_reader = photo_reader(tables)

    def generate(self, model, system, prompt, temperature, schema, timeout_s=None, images=None):
        if system == intake.SYSTEM:
            self.prompts.append(prompt)
            if self.reading is None:
                self.unexpected.append(prompt.rsplit('"""', 2)[-2].strip())
            self.intakes.insert(0, self.reading or draft(scope="out_of_scope"))
        elif system == planner.SYSTEM:
            self.intakes.insert(0, NO_EXTRA_CHECKS)
        elif system == reconciler.SYSTEM:
            self.reconciles.insert(0, careful_sheet)
        return super().generate(model, system, prompt, temperature, schema, timeout_s, images)


class Steps:
    """the customer: says each step in turn; a step that is a function runs between two messages"""

    def __init__(self, reader: Reader, steps: list):
        self.reader, self.steps = reader, list(steps)

    def next(self, turns):
        while self.steps and callable(self.steps[0]):
            self.steps.pop(0)()
        if not self.steps:
            return CustomerTurn(done=True)
        text, self.reader.reading = self.steps.pop(0)
        if text == PHOTO:
            return CustomerTurn(message="Here is the photo.", photo=True, done=False)
        if text.startswith("PRESS:"):
            return CustomerTurn(press=text[6:], done=False)
        return CustomerTurn(message=text, done=False)


@dataclass
class Case:
    type: str
    order: str | None
    state: str
    paid: list[int]
    tickets: list[dict] = field(default_factory=list)
    answer: str | None = None  # the kind of the case's answer, as the grader reads it
    case_id: str = ""


@dataclass
class Ended:
    """a chat that ended: hivemind's replies in order, and what the business keeps"""

    kinds: list[str]
    texts: list[str]
    cases: list[Case]
    chat: str
    prompts: list[str]

    @property
    def paid(self) -> int:
        return sum(sum(c.paid) for c in self.cases)

    def only(self, type_: str, order: str | None) -> Case:
        """the chat's one case"""
        assert [(c.type, c.order) for c in self.cases] == [(type_, order)], self.cases
        return self.cases[0]


@pytest.fixture
def model(test_db):
    return Reader(test_db)


@pytest.fixture
def chat(model, service, shop, test_db_name):
    def run(s, *steps) -> Ended:
        t = harness.run_chat(s, Steps(model, steps), service, shop)
        assert t.error is None and t.customer_error is None, t.error or t.customer_error
        assert model.unexpected == [], "code should have read these alone"
        with db.connect("eval", dbname=test_db_name, row_factory=dict_row) as conn:
            kept = read_records(conn, t.conversation_id)
            # by when the chat first raised each: the cases' own times are on the simulated clock, and tie
            raised = [r["case_id"] for r in conn.execute("select case_id from agent.case_chats where "
                                                         "conversation_id = %s order by created_at",
                                                         (t.conversation_id,))]
        mine = [x for x in t.turns if x["role"] == "assistant"]
        cases = [Case(c["issue_type"], c["order_id"], c["state"],
                      [r["amount_paise"] for r in kept.refunds[c["case_id"]]], kept.tickets[c["case_id"]],
                      kept.reply_kinds.get(c["case_id"]), c["case_id"])
                 for c in sorted(kept.cases, key=lambda c: raised.index(c["case_id"]))]
        for c in kept.cases:  # every ticket complete, whichever way the case came to a person
            if c["state"] in WITH_A_PERSON:
                ok, detail = ticket_right(c, kept.tickets[c["case_id"]], kept.findings.get(c["case_id"], []))
                assert ok, f"{c['issue_type']} on {c['order_id']}: {detail}"
        assert not any(kept.unfinished.values()) and all(len(c.paid) <= 1 for c in cases)  # nothing paid twice
        return Ended([x["kind"] for x in mine], [x["text"] for x in mine], cases, t.conversation_id, model.prompts)
    return run


def ticket_words(shop_rows, case: Case) -> list[str]:
    """what the customer said after the case went to a person, as its ticket keeps it"""
    (ticket,) = case.tickets
    return [r["payload"]["text"] for r in shop_rows(
        "select payload from support.ticket_events where ticket_id = %s and type = 'customer_followup' "
        "order by seq", ticket["ticket_id"])]


@pytest.fixture
def rows(test_db_name):
    def query(sql: str, *args) -> list[dict]:
        with db.connect("admin", dbname=test_db_name, row_factory=dict_row) as conn:
            return conn.execute(sql, args).fetchall()
    return query


def which_item(s, type_=MISSING):
    """a first message that names no item, so hivemind asks which"""
    said = "Something did not come in my order" if type_ == MISSING else "Something was bad in my order"
    return f"{said} {s.order_id}.", reads(issue(type_, order_id=s.order_id))


def first(s):
    """the scenario's own first message, naming the order and the item"""
    if s.kind == "wismo":
        return opening(s), None
    if s.kind == "scope":
        return opening(s), draft(scope=s.case_type)
    case_type = {"cancel": CANCEL, "partner": PARTNER}.get(s.kind, s.case_type)
    return opening(s), reads(issue(case_type, order_id=s.order_id, items=[short_name(i["name"]) for i in s.items],
                                   coupon_code=s.code, wrong_item=s.wrong_item))


# a late delivery


@pytest.mark.parametrize("variant, held_up", [("store_delay", "at the store"), ("rider_delay", "on the way")])
def test_a_late_delivery_is_told_how_late_and_why(chat, data, variant, held_up):
    s = data.pick(f"/delay/{variant}")
    late = f"{s.facts['late_by_min']} minutes"
    why = reads(issue(WISMO, about="P1", wants="why"))
    end = chat(s, first(s), ("Why was it so late?", why), ("That is not an answer. Why was it late?", why))
    end.only(WISMO, s.order_id)
    assert all(late in t and "sorry" in t.lower() and held_up in t and s.order_id in t for t in end.texts)
    assert end.texts[0] != end.texts[1]  # never the same line again


def test_an_order_named_by_its_day_is_the_order_answered_about(chat, data):
    s, day = data.named_by_day()
    end = chat(s, (f"My order from {day.replace('_', ' ')} came very late.", reads(issue(WISMO, day=day))))
    end.only(WISMO, s.order_id)
    assert s.order_id in end.texts[0]


def test_a_refund_asked_for_a_delay_is_about_the_late_order(chat, data):
    s = data.pick("/delay/store_delay")
    end = chat(s, first(s), ("I want a refund for the delay.", reads(issue(REFUND, about="P1", wants="adds"))))
    assert [(c.type, c.order) for c in end.cases] == [(WISMO, s.order_id), (REFUND, s.order_id)]
    assert end.paid == 0 and end.cases[1].state == TO_PERSON


# where is my order, asked again


def test_where_is_my_order_asked_again_stays_on_its_case(chat, data):
    s = data.pick("/wismo/")
    end = chat(s, first(s), ("Where is my order?", None),
               ("How long will it take?", reads(issue(WISMO, about="P1", wants="update"))))
    end.only(WISMO, s.order_id)
    assert all(s.order_id in t for t in end.texts) and set(end.kinds) == {"order_status"}


def test_where_is_my_order_after_asking_about_a_delivered_one_stays_on_it(chat, data):
    s = data.pick("/delay/rider_delay")
    end = chat(s, (f"Where is my order {s.order_id}?", None), ("where is my order", None))
    end.only(WISMO, s.order_id)


def test_cancel_it_is_about_the_order_just_asked_about(chat, data):
    s = data.pick("/wismo/")
    end = chat(s, first(s), ("Then please cancel it.", reads(issue(CANCEL, about="P1", wants="adds"))))
    assert [(c.type, c.order) for c in end.cases] == [(WISMO, s.order_id), (CANCEL, s.order_id)]
    assert "ask_order" not in end.kinds


# answers to "which item?"


def test_leave_it_drops_the_question_and_pays_nothing(chat, data):
    """"Leave it." once read as Coriander Leaves, and paid"""
    s = data.pick("missing_item/store_miss")
    assert any("Leaves" in n for n in data.names(s.order_id))
    end = chat(s, which_item(s), ("Leave it.", reads(issue(MISSING, about="P1", wants="stop"))))
    assert end.cases == [] and end.kinds == ["ask_items", "dropped"]
    assert "which item" not in end.texts[-1].lower()


def test_never_mind_twice_then_ok(chat, data):
    s = data.pick("missing_item/store_miss")
    stop = reads(issue(MISSING, about="P1", wants="stop"))
    end = chat(s, which_item(s), ("Never mind, leave it.", stop), ("No, leave it please.", stop), ("ok", None))
    assert end.cases == [] and end.kinds == ["ask_items", "dropped", "dropped", "thanks"]


def test_leave_that_and_where_is_my_order(chat, data):
    """the question is dropped and the other thing answered; the same order again when asked again"""
    s = data.pick("missing_item/store_miss")
    end = chat(s, which_item(s), ("Leave that. Where is my order?",
                                  reads(issue(MISSING, about="P1", wants="stop"), issue(WISMO))),
               ("Where is my order?", None))
    assert end.paid == 0 and [c.type for c in end.cases] == [WISMO]
    assert "which item" not in " ".join(end.texts[1:]).lower()
    assert end.cases[0].order in end.texts[1] and end.cases[0].order in end.texts[2]


def test_none_of_the_items_came(chat, data):
    """every line of the order is claimed, the item is not asked again, and the usual limits send it to a person"""
    s = data.pick("missing_item/store_miss")
    end = chat(s, which_item(s),
               ("None of the items came.", reads(issue(MISSING, about="P1", all_items=True))),
               ("Nothing came at all.", reads(issue(MISSING, about="P1", wants="disagrees", all_items=True))),
               ("I told you, nothing came.", reads(issue(MISSING, about="P1", wants="disagrees", all_items=True))))
    case = end.only(MISSING, s.order_id)
    assert end.kinds.count("ask_items") == 1 and "ask_again" not in end.kinds
    assert case.state == TO_PERSON and end.paid == 0 and len(case.tickets) == 1
    claimed = case.tickets[0]["handoff"]["claimed"]["items"]
    assert len(claimed) == len(data.names(s.order_id))


def test_everything_was_damaged(chat, data):
    s = data.pick("missing_item/store_miss")
    everything = reads(issue(QUALITY, about="P1", all_items=True))
    end = chat(s, (f"My order {s.order_id} arrived damaged.", reads(issue(QUALITY, order_id=s.order_id))),
               ("All of them.", everything), ("Everything was damaged.", everything))
    end.only(QUALITY, s.order_id)
    assert end.kinds.count("ask_items") == 1 and end.kinds.count("ask_photo") == 1
    assert end.paid <= LIMITS["bod_cap_per_claim_paise"]


def test_a_question_back_gets_our_question_once_more_then_the_answer_is_worked(chat, data):
    s = data.pick("missing_item/store_miss")
    end = chat(s, which_item(s), ("Why do you need that?", reads(issue(MISSING, about="P1", wants="why"))),
               (f"It was the {item(s)}.", reads(issue(MISSING, about="P1", items=[item(s)]))))
    assert end.kinds == ["ask_items", "ask_again", "refunded"]
    assert end.only(MISSING, s.order_id).paid == [s.owed_paise]


def test_an_item_that_is_not_on_the_order_is_asked_about_again(chat, data):
    s = data.pick("missing_item/store_miss")
    end = chat(s, which_item(s), ("The dragon fruit.", reads(issue(MISSING, about="P1", items=["dragon fruit"]))),
               (f"Sorry, it was the {item(s)}.", reads(issue(MISSING, about="P1", items=[item(s)]))))
    assert end.kinds == ["ask_items", "ask_again", "refunded"]
    assert end.only(MISSING, s.order_id).paid == [s.owed_paise]


def test_an_exact_item_name_is_read_by_code(chat, data):
    s = data.pick("missing_item/store_miss")
    end = chat(s, which_item(s), (item(s).upper(), None))
    assert end.only(MISSING, s.order_id).paid == [s.owed_paise]


def test_sorry_i_meant_another_order_moves_the_problem_there(chat, data):
    """the customer named the wrong order: its question is not asked again, and nothing opens on it"""
    s = data.pick("missing_item/store_miss")
    wrong = data.another(s)
    end = chat(s, (f"Something did not come in my order {wrong}.", reads(issue(MISSING, order_id=wrong))),
               (f"Sorry, I meant {s.order_id}.", reads(issue(MISSING, about="P1", order_id=s.order_id,
                                                             wants="disagrees"))), (item(s), None))
    assert end.kinds == ["ask_items", "ask_items", "refunded"]
    assert s.order_id in end.texts[1] and wrong not in end.texts[1]
    assert end.only(MISSING, s.order_id).paid == [s.owed_paise]


def test_the_latest_one_answers_which_order(chat, data):
    s = data.pick("missing_item/store_miss")
    newest = next(o["order_id"] for o in data.mine(s.customer_id)
                  if o["status"] in ("DELIVERED", "PARTIALLY_FULFILLED"))
    thing = data.names(newest)[0]
    end = chat(s, (f"The {thing} did not come in my order.", reads(issue(MISSING, items=[thing]))),
               ("The latest one.", reads(issue(MISSING, about="P1", latest=True))))
    assert end.kinds[0] == "ask_order" and len(end.kinds) == 2
    end.only(MISSING, newest)


def test_an_order_not_found_then_the_button(chat, data):
    s = data.pick("missing_item/store_miss")
    end = chat(s, (f"The {item(s)} did not come in my order ORD-999999.",
                   reads(issue(MISSING, order_id="ORD-999999", items=[item(s)]))), (f"PRESS:{s.order_id}", None))
    assert end.only(MISSING, s.order_id).paid == [s.owed_paise]


def test_hi_first(chat, data):
    s = data.pick("missing_item/store_miss")
    end = chat(s, ("Hi", None), first(s))
    assert end.kinds[0] == "greeting" and end.only(MISSING, s.order_id).paid == [s.owed_paise]


# after a refund


def test_thanks_after_a_refund(chat, data):
    s = data.pick("missing_item/store_miss")
    end = chat(s, first(s), ("Thank you", None))
    assert end.kinds == ["refunded", "thanks"] and end.only(MISSING, s.order_id).paid == [s.owed_paise]


def test_when_will_i_get_the_money_is_outside_the_case_list(chat, data):
    s = data.pick("missing_item/store_miss")
    end = chat(s, first(s), ("When will I get the money?", draft(scope="out_of_scope")))
    assert end.kinds == ["refunded", "out_of_scope"] and end.only(MISSING, s.order_id).paid == [s.owed_paise]


@pytest.mark.parametrize("names_it", [True, False])
def test_the_same_item_claimed_again_is_never_paid_again(chat, data, names_it):
    s = data.pick("missing_item/store_miss")
    end = chat(s, first(s), (f"The {item(s)} did not come, I want my money back.",
                             reads(issue(MISSING, about="P1", wants="disagrees", items=[item(s)] if names_it else []))))
    assert end.kinds == ["refunded", "already_refunded"] and end.only(MISSING, s.order_id).paid == [s.owed_paise]


def test_an_update_and_the_reason_after_a_refund(chat, data):
    s = data.pick("missing_item/store_miss")
    end = chat(s, first(s), ("So what happened with it?", reads(issue(MISSING, about="P1", wants="update"))),
               ("Why?", reads(issue(MISSING, about="P1", wants="why"))))
    case = end.only(MISSING, s.order_id)
    assert case.paid == [s.owed_paise] and case.state == "RESOLVED"  # nothing looked at again
    assert end.kinds[1:] == ["how_it_stands", "how_it_stands"]
    assert all(rupees(s.owed_paise) in t and s.order_id in t for t in end.texts[1:])
    assert end.texts[1] != end.texts[2]


def test_another_item_is_a_new_claim_on_the_same_order(chat, data):
    """it is not a dispute of the first: a second case, its own item, and no item asked"""
    s = data.pick("missing_item/store_miss")
    more = other(data, s)
    end = chat(s, first(s), (f"Also the {more} did not come.",
                             reads(issue(MISSING, about="P1", wants="adds", items=[more]))))
    assert [(c.type, c.order) for c in end.cases] == [(MISSING, s.order_id)] * 2
    assert end.cases[0].paid == [s.owed_paise] and end.cases[1].paid in ([], [data.value(s.order_id, more)])
    assert "ask_items" not in end.kinds and "ask_order" not in end.kinds


def test_another_problem_on_the_same_order(chat, data):
    s = data.pick("missing_item/store_miss")
    more = other(data, s)
    end = chat(s, first(s), (f"Also the {more} was damaged.",
                             reads(issue(QUALITY, about="P1", wants="adds", items=[more]))), (NO_PHOTO, None))
    assert [(c.type, c.order) for c in end.cases] == [(MISSING, s.order_id), (QUALITY, s.order_id)]
    assert end.kinds[1] == "ask_photo" and end.cases[1].paid in ([], [data.value(s.order_id, more)])


# a dispute


@pytest.mark.parametrize("names_it", [True, False])
def test_a_dispute_is_looked_at_again_once_then_goes_to_a_person(chat, data, names_it):
    """the items are never asked again, whether or not the customer names them"""
    s = data.pick("missing_item/false_claim")
    still = reads(issue(MISSING, about="P1", wants="disagrees", items=[item(s)] if names_it else []))
    end = chat(s, first(s), ("No, it really did not come.", still), ("I still say it did not come!", still))
    case = end.only(MISSING, s.order_id)
    assert not {"ask_items", "ask_order", "ask_again"} & set(end.kinds)
    assert case.state == TO_PERSON and len(case.tickets) == 1
    assert end.paid <= LIMITS["bod_cap_per_claim_paise"]


def test_a_dispute_after_a_photo_proved_it_reads_the_photo_again(chat, data, rows):
    """looked at again with no new photo, the case keeps its photo's proof, so the person a second dispute goes to
    sees it proven"""
    s = data.pick("damaged_item/transit_damage")
    still = reads(issue(QUALITY, about="P1", wants="disagrees"))
    end = chat(s, first(s), (PHOTO, None), ("No, that is not right.", still), ("I still say it is wrong!", still))
    case = end.only(QUALITY, s.order_id)
    assert end.kinds == ["ask_photo", "refunded", "already_refunded", "waiting_for_person"]
    assert case.paid == [s.owed_paise] and case.state == TO_PERSON
    sheets = rows("select sheet from agent.fact_sheets where case_id = %s order by fence, round", case.case_id)
    assert len(sheets) == 2 and {c["status"] for r in sheets for c in r["sheet"]["claims"]} == {"corroborated"}


def test_a_refund_disputed_as_the_charge_it_was_for_stays_one_claim(chat, data):
    """refund words first, then the dispute read as the double charge itself: the same case, looked at again once,
    then a person"""
    s = data.pick("/refund_words/")
    still = reads(issue(PAYMENT, about="P1", wants="disagrees"))
    asked = (opening(s), reads(issue(REFUND, order_id=s.order_id)))
    end = chat(s, asked, ("No, that is not right.", still), ("I still say it is wrong!", still))
    case = end.only(REFUND, s.order_id)
    assert end.kinds == ["refunded", "already_refunded", "waiting_for_person"]
    assert case.state == TO_PERSON and case.paid == [s.owed_paise]


def test_are_you_sure_after_a_double_charge_is_put_right(chat, data):
    s = data.pick("duplicate_capture")
    end = chat(s, first(s), ("Are you sure? I still see two charges.",
                             reads(issue(PAYMENT, about="P1", wants="disagrees"))))
    assert end.only(PAYMENT, s.order_id).paid == [s.owed_paise]


# a case with a person


def test_any_update_on_a_case_with_a_person_joins_its_ticket(chat, data, rows):
    s = data.pick("conflicting_records/item_missing")
    end = chat(s, first(s), ("Any update on this?", reads(issue(MISSING, about="P1", wants="update"))),
               ("Why is it taking so long?", reads(issue(MISSING, about="P1", wants="why"))))
    case = end.only(MISSING, s.order_id)
    assert end.kinds == ["waiting_for_person", "already_with_person", "already_with_person"]
    assert case.state == TO_PERSON and end.paid == 0 and case.answer == "waiting_for_person"
    assert ticket_words(rows, case) == ["Any update on this?", "Why is it taking so long?"]


def test_please_hurry_after_a_cancellation_went_to_a_person(chat, data, rows):
    s = data.pick("/cancel/person")
    end = chat(s, first(s), ("Please do it fast.", reads(issue(CANCEL, about="P1", wants="update"))))
    assert ticket_words(rows, end.only(CANCEL, s.order_id)) == ["Please do it fast."]


def test_more_about_the_delivery_partner_joins_the_report(chat, data, rows):
    s = data.pick("/partner/")
    more = "He also asked me for 50 rupees extra."
    end = chat(s, first(s), (more, reads(issue(PARTNER, about="P1", wants="adds"))))
    assert ticket_words(rows, end.only(PARTNER, s.order_id)) == [more]


def test_the_difference_on_a_coupon_is_with_a_person(chat, data, rows):
    s = data.pick("coupon_misapplied/wrong_amount")
    more = "So will I get the difference back?"
    end = chat(s, first(s), (more, reads(issue(COUPON, about="P1", wants="update"))))
    case = end.only(COUPON, s.order_id)
    assert ticket_words(rows, case) == [more] and case.answer == COUPON_KIND[s.variant]  # the answer, not the note


@pytest.mark.parametrize("reading", [
    draft(scope="safety"), reads(issue(PARTNER, about="P1", wants="update"))], ids=["as safety", "as an update"])
def test_safety_again_joins_its_ticket(chat, data, rows, reading):
    s = data.pick("/scope/safety")
    end = chat(s, first(s), ("I am really scared. Is someone coming?", reading))
    assert ticket_words(rows, end.only("safety", None)) == ["I am really scared. Is someone coming?"]


# a cancellation


@pytest.mark.parametrize("says", ["Where is {order}? It is taking ages.", "Was {order} cancelled?",
                                  "Please do not cancel {order}, I am still waiting."])
def test_an_order_is_cancelled_only_in_the_customers_own_words(chat, data, says):
    """the one thing that cannot be undone: read as a cancellation the customer did not ask for, it is asked about"""
    s = data.pick("/cancel/cancelled")
    end = chat(s, (says.format(order=s.order_id), reads(issue(CANCEL, order_id=s.order_id))))
    assert end.kinds == ["ask_cancel"] and end.cases == [] and s.order_id in end.texts[-1]


@pytest.mark.parametrize("answer", ["PRESS:Yes, cancel it", "yes", "Yes please cancel it"])
def test_yes_cancels_the_order_asked_about(chat, data, answer):
    s = data.pick("/cancel/cancelled")
    end = chat(s, (f"{s.order_id} is no use to me now.", reads(issue(CANCEL, order_id=s.order_id))),
               (answer, None))
    assert end.kinds == ["ask_cancel", "cancelled"] and end.only(CANCEL, s.order_id).paid == [s.owed_paise]


@pytest.mark.parametrize("answer", ["no", "No, don't cancel it"])
def test_no_leaves_the_order_as_it_is(chat, data, answer):
    s = data.pick("/cancel/cancelled")
    end = chat(s, (f"Where is {s.order_id}? It is taking ages.", reads(issue(CANCEL, order_id=s.order_id))),
               (answer, None), ("ok", None))
    assert end.kinds == ["ask_cancel", "dropped", "thanks"] and end.cases == []


def test_is_it_cancelled_is_answered_from_the_order(chat, data):
    s = data.pick("/cancel/cancelled")
    end = chat(s, first(s), ("Is it cancelled now?", reads(issue(CANCEL, about="P1", wants="update"))))
    assert end.only(CANCEL, s.order_id).paid == [s.owed_paise]
    assert "was cancelled at" in end.texts[-1] and s.order_id in end.texts[-1]


# a photo


def test_a_side_question_about_the_photo_then_the_photo(chat, data):
    s = data.pick("damaged_item/store_damage")
    end = chat(s, first(s), ("What kind of photo?", reads(issue(QUALITY, about="P1", wants="why"))), (PHOTO, None))
    assert end.kinds == ["ask_photo", "ask_again", "refunded"]
    assert end.only(QUALITY, s.order_id).paid == [s.owed_paise]


# two orders in one chat


def test_a_follow_up_goes_to_the_order_it_is_about(chat, data):
    """the late order, then another order's item; "why was the first one late?" is about the late order"""
    s = data.pick("/delay/store_delay")
    second = data.another(s)
    thing = data.names(second)[0]
    end = chat(s, first(s),
               (f"And the {thing} did not come in {second}.", reads(issue(MISSING, order_id=second, items=[thing]))),
               ("But why was the first one so late?", reads(issue(WISMO, about="P2", wants="why"))))
    assert [(c.type, c.order) for c in end.cases] == [(WISMO, s.order_id), (MISSING, second)]
    assert s.order_id in end.texts[-1] and second not in end.texts[-1] and "at the store" in end.texts[-1]


def test_a_new_problem_that_names_no_order_is_asked_about_never_guessed(chat, data):
    s = data.pick("/delay/store_delay")
    second = data.another(s)
    thing = data.names(second)[0]
    end = chat(s, first(s), (f"The {thing} did not come.", reads(issue(MISSING, items=[thing]))))
    assert end.kinds[-1] == "ask_order" and len(end.cases) == 1


def test_where_is_my_order_after_a_claim_is_the_one_on_its_way(chat, data):
    """the chat was about a delivered order's item: "where is my order" is the customer's order still coming"""
    live = ("PLACED", "CONFIRMED", "PACKING", "PACKED", "OUT_FOR_DELIVERY")
    customer, coming, old = next((c, next(o for o in mine if o["status"] in live),
                                  next(o for o in mine if o["status"] == "DELIVERED"))
                                 for c in sorted({o["customer_id"] for o in data.orders})
                                 if (mine := data.mine(c)) and {o["status"] for o in mine} & set(live)
                                 and "DELIVERED" in {o["status"] for o in mine})
    s = replace(data.pick("missing_item/store_miss"), customer_id=customer, order_id=old["order_id"])
    thing = data.names(s.order_id)[0]
    end = chat(s, (f"The {thing} did not come in {s.order_id}.",
                   reads(issue(MISSING, order_id=s.order_id, items=[thing]))), ("Where is my order?", None))
    assert coming["order_id"] in end.texts[-1] and end.cases[-1].order == coming["order_id"]


# a person's decision


def decides(shop, rows, service, **body):
    """the executive decides the chat's open ticket, and the relay carries it"""
    def step():
        ticket = rows("select ticket_id, case_id from support.tickets order by created_at desc, ticket_id limit 1")[0]
        token = auth.issue_console_token("EXEC-02")[0]
        made = shop.post(f"/v1/console/tickets/{ticket['ticket_id']}/decision", json=body,
                         headers={"Authorization": f"Bearer {token}"})
        assert made.status_code == 200, made.text
        Relay(service.deps.tickets).poll_once()
    return step


def test_why_after_a_person_said_no(chat, data, shop, rows, service):
    s = data.pick("conflicting_records/item_missing")
    end = chat(s, first(s), decides(shop, rows, service, decision="reject", reason="cannot_be_confirmed"),
               ("Why?", reads(issue(MISSING, about="P1", wants="why"))))
    case = end.only(MISSING, s.order_id)
    assert case.state == "RESOLVED" and end.kinds[-1] == "how_it_stands"
    assert replies.REJECT_WORDS["cannot_be_confirmed"] in end.texts[-1]
    assert "refused by a person" in end.prompts[-1]  # the model was told how the case stands now


def test_a_dispute_after_a_person_said_no_goes_back_to_a_person(chat, data, shop, rows, service):
    s = data.pick("conflicting_records/item_missing")
    end = chat(s, first(s), decides(shop, rows, service, decision="reject", reason="cannot_be_confirmed"),
               ("That is wrong, it never came.", reads(issue(MISSING, about="P1", wants="disagrees"))))
    case = end.only(MISSING, s.order_id)
    assert case.state == TO_PERSON and case.paid == [] and "ask_items" not in end.kinds


def test_a_persons_message_keeps_the_question_that_was_open(chat, data, shop, rows, service):
    """the item was asked on one order while a person decided another case: the answer still lands"""
    s = data.pick("conflicting_records/item_missing")
    second = data.another(s)
    thing = data.names(second)[0]
    end = chat(s, first(s), (f"Something was missing in {second} too.", reads(issue(MISSING, order_id=second))),
               decides(shop, rows, service, decision="reject", reason="cannot_be_confirmed"), (thing, None))
    assert [(c.type, c.order) for c in end.cases] == [(MISSING, s.order_id), (MISSING, second)]


# the customer's own words decide what costs money or drops a claim


def test_all_items_counts_only_when_the_customer_said_so(chat, data):
    s = data.pick("missing_item/store_miss")
    end = chat(s, (f"Something did not come in my order {s.order_id}.",
                   reads(issue(MISSING, order_id=s.order_id, all_items=True))))
    assert end.kinds == ["ask_items"] and end.cases == []


def test_stop_counts_only_when_the_customer_said_so(chat, data):
    s = data.pick("missing_item/store_miss")
    end = chat(s, which_item(s), ("It was in the bag list.", reads(issue(MISSING, about="P1", wants="stop"))))
    assert end.kinds == ["ask_items", "ask_again"] and end.cases == []
