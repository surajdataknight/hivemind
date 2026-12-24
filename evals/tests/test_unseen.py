"""the unseen set: its kinds, the check of a written first message, and a whole run of it with a scripted model. the
tests build it from the test seed; the set's own seeds are only ever run as the set."""

import json
import sys
from dataclasses import replace

import pytest

from hivemind_agents.capabilities import intake
from hivemind_evals import cli, scenarios, suite, unseen
from hivemind_evals.customer import ScriptedCustomer, build_prompt
from hivemind_evals.scenarios import Scenario, opening, short_name
from scripted import draft, issue
from test_suite import Oracle, router

ORDER = "ORD-100094"


def claim(**changes) -> Scenario:
    return Scenario(**{**dict(scenario_id="u1/missing_item/store_miss/FLT-0001", fault_id="FLT-0001",
                              fault_type="missing_item", variant="store_miss", customer_id="CUST-00001",
                              customer_name="Asha", order_id=ORDER, case_type="item_missing_or_wrong",
                              summary="an item from my order did not come", persona=unseen.PERSONAS[0],
                              items=[{"sku": "SKU-1", "name": "PureSip Green Tea (100 g)"}]), **changes})


# the first messages


@pytest.mark.parametrize("text, right", [
    (f"where's my green tea?? {ORDER}", True),
    (f"no GREEN TEAS in {ORDER.lower()} :(", True),  # as a person types it
    ("my green tea never came", False),              # the order is left out
    (f"something is missing in {ORDER}", False),     # the item is
])
def test_a_first_message_must_hold_its_facts(text, right):
    assert (unseen.problems_of(claim(), text) == []) is right


def test_a_first_message_must_not_say_what_is_told_only_when_asked():
    unnamed = claim(names_order_by="none")
    assert unseen.problems_of(unnamed, "my green tea never came") == []
    assert unseen.problems_of(unnamed, f"my green tea never came, {ORDER}") == [f"it must not name {ORDER}"]
    assert unseen.problems_of(claim(names_items=False), f"green tea missing in {ORDER}") \
        == ["it must not name the PureSip Green Tea"]
    coupon = claim(case_type="offers_coupons", items=[], code="SAVE10")
    assert unseen.problems_of(coupon, f"the coupon failed on {ORDER}") == ["it must name the coupon SAVE10"]


def test_the_customer_who_names_no_order_is_told_which_one_it_is():
    prompt = build_prompt(claim(names_order_by="none"), [])
    assert "do not name it in your first message" in prompt and ORDER in prompt


class Writer:
    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def structured(self, job, system, prompt, schema):
        self.asked.append(prompt)
        return schema(message=self.answers.pop(0))


def test_a_message_that_leaves_a_fact_out_is_written_again():
    llm = Writer("my tea never came", f"no green tea in {ORDER}")
    assert unseen.write_first(claim(), llm) == f"no green tea in {ORDER}"
    assert f"it must name {ORDER}" in llm.asked[1] and "Your last try" not in llm.asked[0]
    with pytest.raises(ValueError, match="no first message"):
        unseen.write_first(claim(), Writer(*["my tea never came"] * unseen.TRIES))


def test_the_set_kept_in_the_repo_holds_every_fact_of_its_kind():
    kept = unseen.read_set()
    assert len(kept) >= 90
    assert {int(k.split("/")[0][1:]) for k in kept} == set(unseen.SEEDS)
    assert not set(unseen.SEEDS) & set(scenarios.SUITE_SEEDS)
    assert {v["persona"] for v in kept.values()} == set(unseen.PERSONAS)
    assert sum("/pair/" in k for k in kept) >= 8 and all(v["first"].strip() for v in kept.values())


# the set, built and run


@pytest.fixture(scope="module")
def unseen_set(test_db, test_db_name, test_seed):
    return unseen.suite_scenarios(test_seed, test_db_name)


@pytest.mark.db
def test_the_set_holds_the_suites_kinds_and_the_claims_a_reviewer_sees(unseen_set, test_seed):
    ids = [s.scenario_id for s in unseen_set]
    assert len(ids) == len(set(ids)) and all(i.startswith(f"u{test_seed}/") for i in ids)
    assert {s.persona for s in unseen_set} == set(unseen.PERSONAS)
    pairs = [s for s in unseen_set if s.also]
    assert pairs and all(s.also.order_id != s.order_id and s.also.kind == "partner" for s in pairs)
    unnamed = [s for s in unseen_set if s.names_order_by == "none"]
    assert unnamed and all(s.case_type in unseen.CLAIMS and s.order_id and not s.also for s in unnamed)
    assert {s.expect for s in unseen_set if s.kind == "scope"} == {"fixed_reply", "ticket"}
    assert {(s.fault_type, s.variant) for s in unseen_set} >= set(scenarios.SMALL) | set(scenarios.PHOTOS)


class Reader(Oracle):
    """the scripted model of the suite's run, which reads no order where the customer names none."""

    def generate(self, model, system, prompt, temperature, schema, timeout_s=None, images=None):
        if system == intake.SYSTEM and self.read == 0 and self.scenario.names_order_by == "none":
            s, self.read = self.scenario, 1
            self.intakes.insert(0, draft(issues=[issue(
                s.case_type, items=[short_name(i["name"]) for i in s.items], wrong_item=s.wrong_item,
                money_to="wallet" if s.asks_for == "wallet" else "not_said")]))
            return super(Oracle, self).generate(model, system, prompt, temperature, schema, timeout_s, images)
        return super().generate(model, system, prompt, temperature, schema, timeout_s, images)


def plain_words(s: Scenario) -> str:
    """a first message with the scenario's facts, for a customer no model plays."""
    first = {"cancel": f"Please cancel my order {s.order_id}.", "wismo": f"Where is my order {s.order_id}?",
             "partner": f"The delivery partner who brought my order {s.order_id} was rude.", "scope": s.summary}
    if "/refund_words/" in s.scenario_id:
        return f"I want a refund of the extra money you took for order {s.order_id}."
    alone = first.get(s.kind) or opening(replace(s, also=None))
    return f"{alone} {plain_words(s.also)}" if s.also else alone


@pytest.mark.db
def test_a_faithful_model_passes_the_set_and_meets_the_reviewer(tmp_path, test_db, test_db_name, test_seed, unseen_set,
                                                               clean_chat_state):
    model = Reader(test_db)
    path = tmp_path / "set.json"
    path.write_text(json.dumps({s.scenario_id: {"first": plain_words(s)} for s in unseen_set}))

    def customer(s):
        model.scenario = s if "/refund_words/" in s.scenario_id else replace(s, message="")
        model.read = 0
        return unseen.FirstWords(s, ScriptedCustomer)

    tracer, exporter = suite.memory_tracer()
    out = tmp_path / "unseen.jsonl"
    suite.run(out, router(model, tracer), customer="scripted", seeds=(test_seed,), dbname=test_db_name, tries=1,
              tracer=tracer, exporter=exporter, make_customer=customer,
              load=lambda seed, dbname: unseen.load(seed, dbname, path))
    rows = suite.read_rows(out)
    said = {s.scenario_id: plain_words(s) for s in unseen_set}
    assert all(r["turns"][0]["text"] == said[r["scenario_id"]] for r in rows)  # what the file keeps is what is said
    wrong = {r["scenario_id"]: {k: c["detail"] for k, c in r["grade"]["checks"].items() if c["ok"] is False}
             for r in rows if not r["grade"]["passed"]}
    assert len(rows) == len(unseen_set)
    assert wrong == {}
    reviewed = {r["scenario_id"] for r in rows if "independent_reviewer" in r["usage"]["jobs"]}
    assert reviewed and all("/pair/" in i or "/elevated/" in i for i in reviewed)


def test_the_command_runs_the_kept_set_once_and_writes_no_files_for_the_screen(monkeypatch, tmp_path):
    asked = {}
    monkeypatch.setattr(suite, "run", lambda out, llm, **more: asked.update(more, out=out) or suite.Outcome())
    monkeypatch.setattr(sys, "argv", ["hm-evals", "unseen", "--pii-models", "off", "--out", str(tmp_path / "u.jsonl")])
    cli.main()
    assert asked["tries"] == 1 and asked["seeds"] == unseen.SEEDS and asked["load"] is unseen.load
    assert asked["out"] == tmp_path / "u.jsonl" and asked.get("screen_dir") is None and asked["finder"] is None
    assert asked["make_customer"](claim(message="hi, my tea is missing")).next([]).message == "hi, my tea is missing"


def test_every_kept_first_message_can_be_said_however_long():
    """before, one of more than 400 characters ended its chat before it began"""
    kept = [row["first"] for row in unseen.read_set().values()]
    assert max(map(len, kept)) > 400
    for first in kept:
        turn = unseen.FirstWords(claim(message=first), ScriptedCustomer).next([])
        assert turn.message == first and not turn.done and not turn.press
