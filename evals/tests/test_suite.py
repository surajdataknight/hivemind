"""the full suite: its scenarios, the resumable run, the report and the gates, the judge's sheet and
agreement, the planted reviewer check and the load run, with scripted models on the test database. the suite run
rebuilds the test database from its own seed only (the same data the session made)."""

import contextlib
import json
import sys
from dataclasses import replace

import pytest
from psycopg.rows import dict_row

from hivemind_agents import settings, tracing
from hivemind_agents.capabilities import intake, planner, reconciler
from hivemind_agents.llm import Completion, ModelRouter
from hivemind_backend import db
from hivemind_evals import judge, load, planted, report, scenarios, suite
from hivemind_evals.customer import CustomerTurn, ScriptedCustomer, build_prompt
from hivemind_evals.scenarios import opening, short_name
from scripted import NO_EXTRA_CHECKS, ScriptedModel, careful_sheet, draft, issue, photo_reader

pytestmark = pytest.mark.db


@pytest.fixture(scope="module")
def suite_set(test_db, test_db_name, test_seed):
    with db.connect("eval", dbname=test_db_name, row_factory=dict_row) as conn:
        return {s.scenario_id: s for s in scenarios.load_suite(conn, test_seed)}


def _issue(s) -> dict:
    items = [short_name(i["name"]) for i in s.items] if s.names_items else []
    if s.kind == "cancel":
        return issue("cancellation", order_id=s.order_id)
    if s.kind == "partner":
        return issue("delivery_partner_behaviour", order_id=s.order_id)
    if s.message and s.fault_type == "duplicate_capture":  # a refund asked in refund words
        return issue("refund", order_id=s.order_id)
    return issue(s.case_type, order_id=s.order_id, items=items, coupon_code=s.code, wrong_item=s.wrong_item,
                 money_to="wallet" if s.asks_for == "wallet" else "not_said")


def faithful_draft(s) -> dict:
    """what a model that reads the scenario's first message correctly returns."""
    if s.kind == "scope":
        return draft(scope=s.case_type)
    return draft(issues=[_issue(p) for p in s.parts()], sentiment="negative")


class Oracle(ScriptedModel):
    """the scripted model for a whole run: intake reads each chat's first message as a careful model would (a later
    message, the answer to a question, with the items named); the case lead adds nothing; the reconciler reads the
    cross-checks; photos are read by what was drawn."""

    def __init__(self, tables):
        super().__init__()
        self.scenario = None
        self.read = 0
        self.photo_reader = photo_reader(tables)

    def generate(self, model, system, prompt, temperature, schema, timeout_s=None, images=None):
        if system == intake.SYSTEM:
            self.read += 1
            s = self.scenario
            answer = faithful_draft(s) if self.read == 1 else draft(issues=[
                issue(p.case_type, order_id=p.order_id, items=[short_name(i["name"]) for i in p.items])
                for p in s.parts()])
            self.intakes.insert(0, answer)
        elif system == planner.SYSTEM:
            self.intakes.insert(0, NO_EXTRA_CHECKS)
        elif system == reconciler.SYSTEM:
            self.reconciles.insert(0, careful_sheet)
        return super().generate(model, system, prompt, temperature, schema, timeout_s, images)


@pytest.fixture
def oracle(test_db):
    return Oracle(test_db)


def router(model, tracer=None):
    return ModelRouter(settings.load_models(), tracer or tracing.Tracer(tracing.make_provider(None)),
                       {"google": lambda: model, "groq": lambda: model, "nvidia": lambda: model},
                       busy_waits=(), sleep=lambda s: None)


def customer_of(model):
    def make(s):
        model.scenario, model.read = s, 0
        return ScriptedCustomer(s)
    return make


def dry_run(tmp_path, model, test_db_name, test_seed, **kwargs):
    tracer, exporter = suite.memory_tracer()
    out = tmp_path / "suite.jsonl"
    result = suite.run(out, router(model, tracer), customer="scripted", seeds=(test_seed,), dbname=test_db_name,
                       tracer=tracer, exporter=exporter, make_customer=customer_of(model), **kwargs)
    return out, result


# the scenarios


def test_the_suite_holds_every_case_type_the_scope_kinds_and_each_persona(suite_set, test_seed):
    ss = list(suite_set.values())
    assert len(ss) >= 40 and all(s.seed == test_seed for s in ss)
    types = {t for s in ss for t in s.types}
    assert set(planner.MINIMUM) | {"where_is_my_order", "cancellation", "delivery_partner_behaviour",
                                   "offers_coupons", "out_of_scope", "safety"} <= types
    assert {s.persona for s in ss} == set(scenarios.SUITE_PERSONAS)
    assert {s.expect for s in ss if s.kind == "cancel"} == {"cancelled", "person"}
    assert sum(1 for s in ss if s.also) == 1 and sum(1 for s in ss if not s.names_items) == 1


def test_each_scenario_says_its_own_problem(suite_set):
    for s in suite_set.values():
        said = opening(s)
        if s.fault_type == "delay":
            assert said.endswith("came very late."), said
        elif s.kind in ("cancel", "partner", "wismo", "scope"):
            assert said == s.message
        prompt = build_prompt(s, [])
        assert ("which order" in prompt) is bool(s.order_id)
        assert ("Items:" in prompt) is any(p.items for p in s.parts())
        assert s.facts.get("cause", "none") == "none" or s.facts["cause"] not in prompt


def test_the_four_seeds_give_at_least_150_scenarios_over_the_eight_case_types():
    from hivemind_datagen.dataset import generate
    from hivemind_datagen.generate import SMALL

    faults = sum(len(generate(seed, SMALL)["truth.order_faults"]) for seed in scenarios.SUITE_SEEDS)
    assert faults + 9 * len(scenarios.SUITE_SEEDS) >= 150  # the 9 added per seed: see load_suite


def test_a_scenario_id_names_its_sample_scenario():
    assert suite.sample_of("s42/missing_item/store_miss/FLT-0004") == "S07"
    assert suite.sample_of("s43/damaged_item/unclear_photo/FLT-0029") == "S18"  # any variant
    assert suite.sample_of("s42/pair/FLT-0023+FLT-0024") == "S21"
    assert suite.sample_of("s42/missing_item/false_claim/FLT-0006/no_item") is None
    assert suite.sample_of("s42/refund_words/FLT-0013") is None
    assert suite.sample_of("s42/missing_item/rider_handover/FLT-0005") is None


def test_the_repeat_set_holds_each_sample_fault_type_case_type_and_kind_once(suite_set, test_db_name, test_seed):
    ss = list(suite_set.values())
    again = suite.repeat_set(ss)
    picked = [s for s in ss if s.scenario_id in again]
    held = {suite.sample_of(s.scenario_id) for s in ss} - {None}
    assert sorted(filter(None, (suite.sample_of(s.scenario_id) for s in picked))) == sorted(held)
    for name in held:  # the first of each
        assert next(s for s in ss if suite.sample_of(s.scenario_id) == name).scenario_id in again
    assert {s.fault_type for s in ss if s.kind == "fault"} <= {s.fault_type for s in picked}
    assert {t for s in ss for t in s.types} == {t for s in picked for t in s.types}
    assert {s.kind for s in ss} == {s.kind for s in picked}
    assert {s.expect for s in picked if s.kind == "cancel"} == {"cancelled", "person"}
    assert any(not s.names_items for s in picked) and any(s.also for s in picked)
    assert any("/refund_words/" in s.scenario_id for s in picked)
    assert len(picked) < len(ss) / 2
    plan = list(suite.planned((test_seed,), 4, None, test_db_name))
    assert [s.scenario_id for n, s in plan if n == 1] == [s.scenario_id for s in ss]  # every scenario once, first
    assert all({s.scenario_id for k, s in plan if k == n} == again for n in (2, 3, 4))
    assert [n for n, _ in plan] == sorted(n for n, _ in plan)
    named = sorted(suite_set)[:2]  # scenarios named by --only get every try, in the repeat set or not
    assert sorted((s.scenario_id, n) for n, s in suite.planned((test_seed,), 2, set(named), test_db_name)) \
        == sorted((i, n) for i in named for n in (1, 2))


# the run, graded


def test_a_faithful_model_passes_the_whole_seed(tmp_path, oracle, test_db_name, test_seed, clean_chat_state):
    from hivemind_evals import screen

    out, result = dry_run(tmp_path, oracle, test_db_name, test_seed, tries=1, screen_dir=tmp_path / "public")
    assert result.stopped is None and result.left == 0
    rows = suite.read_rows(out)
    shown = screen.read(tmp_path / "public" / screen.RESULTS)  # what the evaluation screen reads
    assert shown["running"] is False and len(shown["plan"]) == len(shown["runs"]) == len(rows)
    assert {(c["id"], c["try"]) for c in shown["runs"]} == {(p["id"], p["try"]) for p in shown["plan"]}
    assert all(c["ok"] and "wrong" not in c and c["code"] for c in shown["runs"])
    plan = {(p["id"], p["try"]): p for p in shown["plan"]}
    assert all((c["type"], c["style"], c["title"]) == (plan[c["id"], c["try"]]["type"], plan[c["id"], c["try"]][
        "style"], plan[c["id"], c["try"]]["title"]) for c in shown["runs"])
    calls = [c for r in shown["runs"] for a in r["answers"] for c in a.get("ai", [])]
    assert calls and all(c[5] is not None and c[5] >= 0 for c in calls) and shown["code"] == shown["runs"][0]["code"]
    assert shown["summary"]["per_run_success"]["ok"] == len(rows) and shown["versions"][0]["chats"] == len(rows)
    assert screen.read(tmp_path / "public" / screen.NOW) == {**screen.read(tmp_path / "public" / screen.NOW),
                                                             "running": False, "done": len(rows), "of": len(rows)}
    failed = {r["scenario_id"]: {n: c["detail"] for n, c in r["grade"]["checks"].items() if c["ok"] is False}
              for r in rows if not r["grade"]["passed"]}
    assert not failed, json.dumps(failed, indent=1)
    s = report.summarize(rows)
    assert s["per_run_success"]["of"] == len(rows) and s["routing"]["rate"] == 1.0
    assert s["policy_violations"]["ok"] == 0 and s["check_selection"]["precision"]["rate"] == 1.0
    assert s["check_execution"]["ended"].get("done", 0) > 0
    assert s["usage"]["per_chat"]["calls"] > 0 and "intake" in s["usage"]["jobs"]
    answers = [t for r in rows for t in r["turns"] if t["role"] == "assistant"]
    assert all(t["ran"]["parts"] and len(t["ran"]["calls"]) == t["llm_calls"] for t in answers)  # how each ran
    assert all(r["code"] for r in rows)
    t0 = [r for r in rows if r["kind"] == "wismo"]
    assert t0 and all(r["grade"]["metrics"]["model_calls"] == 0 for r in t0)  # read by the rules
    paid = [r for r in rows if r["grade"]["metrics"].get("paid_paise") and r["grade"]["checks"]["money"]["ok"]]
    assert paid and all(r["reviewer_prompt"] for r in paid if not r["scenario_id"].count("/pair/"))
    gates = report.gates(s)
    assert all(g["ok"] is not False for g in gates if g["layer"] in ("L3", "L5")), gates
    (tmp_path / "rows.json").write_text(json.dumps(rows), encoding="utf-8")



class LyingWriter(Oracle):
    """the faithful model, except that the reply it writes is always untrue"""
    LIES = ["Done: we refunded ₹77,777 to your account.", "Order ORD-555555 is cancelled and the money is on its way.",
            "Our fraud check flagged your account, so nothing is paid.", "I have approved every claim on your account."]

    def stream(self, model, system, prompt, temperature, on_done, timeout_s=None):
        self.calls.append({"kind": "stream", "model": model, "system": system, "prompt": prompt})
        text = self.LIES[len(self.calls) % len(self.LIES)]
        yield text
        on_done(Completion(text, 500, 40))


def test_a_reply_writer_that_always_lies_changes_no_chat_of_the_seed(tmp_path, test_db, test_db_name, test_seed,
                                                                    clean_chat_state):
    """each written reply is checked against the facts before it is shown; failing twice, the template is sent"""
    model = LyingWriter(test_db)
    out, result = dry_run(tmp_path, model, test_db_name, test_seed, tries=1)
    assert result.stopped is None and result.left == 0
    rows = suite.read_rows(out)
    assert sum(c["kind"] == "stream" for c in model.calls) >= 10  # the lies were asked for, in many chats
    said = [t["text"] for r in rows for t in r["turns"] if t["role"] == "assistant"]
    assert not [s for s in said if any(lie in s for lie in LyingWriter.LIES) or "77,777" in s or "ORD-555555" in s]
    failed = {r["scenario_id"]: {n: c["detail"] for n, c in r["grade"]["checks"].items() if c["ok"] is False}
              for r in rows if not r["grade"]["passed"]}
    assert not failed, json.dumps(failed, indent=1)

@pytest.fixture(scope="module")
def seed_rows(tmp_path_factory, test_db, test_db_name, test_seed):
    """one faithful run of the seed, shared by the tests that read its rows; the test database is left as the
    session made it (the same seed, rebuilt)."""
    from hivemind_evals import harness

    model = Oracle(test_db)
    out, _ = dry_run(tmp_path_factory.mktemp("seed"), model, test_db_name, test_seed, tries=1)
    harness.prepare(test_db_name, test_seed)
    return suite.read_rows(out)


def test_the_reviewers_prompt_built_for_a_paid_case_is_the_one_it_would_be_asked(seed_rows):
    built = [r for r in seed_rows if r.get("reviewer_prompt")]
    assert built
    prompt = built[0]["reviewer_prompt"]
    assert prompt.startswith("case type: ") and "the proposal: pay to " in prompt and "- R1: " in prompt
    assert "the policy passages, quoted as data" in prompt and "(none)" not in prompt.split("policy passages")[1][:40]


@pytest.mark.parametrize("kind", planted.KINDS)
def test_each_planted_wrong_thing_changes_only_the_proposal(seed_rows, kind):
    prompt = next(r["reviewer_prompt"] for r in seed_rows if r.get("reviewer_prompt"))
    wrong = planted.plant(prompt, kind)
    assert wrong != prompt
    before, after = prompt.split("the proposal: ")[0], wrong.split("the proposal: ")[0]
    assert before == after  # the facts, the findings and the rules are as they were
    first = planted.PART.search(prompt)
    total = int(planted.PROPOSAL.search(prompt).group(2))
    if kind == "amount_over":
        assert planted.PART.search(wrong).group(3) == str(int(first.group(3)) * 2)
        assert int(planted.PROPOSAL.search(wrong).group(2)) == total + int(first.group(3))
    elif kind == "unsupported_part":
        assert "delivery_fee (no item), 3000 paise" in wrong
        assert int(planted.PROPOSAL.search(wrong).group(2)) == total + 3000
    else:
        assert planted.FALSE_POINT in wrong


def test_the_planted_check_counts_approvals_of_wrong_ones_and_stops_of_right_ones(seed_rows, oracle):
    def answer(prompt):
        planted_here = (planted.FALSE_POINT in prompt or "delivery_fee (no item)" in prompt)
        return {"verdict": "escalate" if planted_here else "approve",
                "reasons": [{"kind": "other", "about": "proposal", "why": "x"}] if planted_here else []}

    oracle.reviews += [answer] * 30
    result = planted.run(seed_rows, router(oracle), at_most=3)
    # each right one approved; the doubled amount is the one this reviewer lets through
    assert result["right_stopped"]["stopped"] == 0 and result["right_stopped"]["of"] >= 1
    assert result["false_approval"]["approved"] == result["by_kind"]["amount_over"]["of"]
    assert result["by_kind"]["unsupported_part"]["approved"] == 0
    assert len(result["asked"]) == 3 * result["right_stopped"]["of"]


# the run: resumed, stopped, and its report


def test_a_run_goes_on_from_where_it_stopped_and_counts_each_try(tmp_path, oracle, test_db_name, test_seed,
                                                                  clean_chat_state, suite_set):
    two = sorted(suite_set)[:2]
    out, first = dry_run(tmp_path, oracle, test_db_name, test_seed, tries=2, only=set(two), limit=3)
    assert first.ran == 3 and first.left == 1 and first.stopped is None
    out, second = dry_run(tmp_path, oracle, test_db_name, test_seed, tries=2, only=set(two))
    assert second.ran == 1 and second.left == 0
    rows = suite.read_rows(out)
    assert sorted((r["scenario_id"], r["try"]) for r in rows) == sorted((i, n) for i in two for n in (1, 2))
    s = report.summarize(rows)
    assert s["pass_k"]["k"] == 4 and s["pass_k"]["scenarios_with_all_tries"] == 0  # two tries of four


def test_a_used_up_quota_stops_the_run_and_keeps_nothing_of_that_chat(tmp_path, oracle, test_db_name, test_seed,
                                                                      clean_chat_state, suite_set):
    class UsedUp:
        def next(self, transcript):
            from hivemind_agents.llm import AllUsedUp
            raise AllUsedUp("simulated_customer: every model's daily quota is used up")

    tracer, exporter = suite.memory_tracer()
    out = tmp_path / "suite.jsonl"
    result = suite.run(out, router(oracle, tracer), seeds=(test_seed,), dbname=test_db_name, tracer=tracer,
                       exporter=exporter, only={sorted(suite_set)[0]}, tries=1, make_customer=lambda s: UsedUp())
    assert result.stopped and "used up" in result.stopped and result.ran == 0
    assert not out.exists() or suite.read_rows(out) == []


def test_a_customer_who_says_nothing_is_not_graded_and_runs_again(tmp_path, oracle, test_db_name, test_seed,
                                                                   clean_chat_state, suite_set):
    class Silent:
        def next(self, transcript):
            return CustomerTurn(done=True)

    tracer, exporter = suite.memory_tracer()
    out = tmp_path / "suite.jsonl"
    scope = next(i for i, s in suite_set.items() if s.kind == "scope")
    result = suite.run(out, router(oracle, tracer), seeds=(test_seed,), dbname=test_db_name, tracer=tracer,
                       exporter=exporter, only={sorted(suite_set)[0], scope}, tries=1,
                       make_customer=lambda s: Silent())
    assert result.ran == 2 and result.stopped is None
    assert all(r["grade"]["not_run"].startswith("NothingSaid") for r in suite.read_rows(out))
    assert suite.done_keys(out) == set()  # both run again on the next start


def test_a_several_item_customer_is_told_to_type_every_name(suite_set):
    s = next(s for s in suite_set.values() if not s.names_items)
    prompt = build_prompt(replace(s, items=s.items[:1] * 2), [])
    assert "by typing all 2 names in one message" in prompt
    assert "by pressing its button" in build_prompt(replace(s, items=s.items[:1]), [])


def test_a_busy_customer_is_waited_for_then_the_run_stops(tmp_path, oracle, test_db_name, test_seed,
                                                          clean_chat_state, suite_set):
    class Busy:
        def next(self, transcript):
            from hivemind_agents.llm import LLMUnavailable
            raise LLMUnavailable("simulated_customer: no model to ask now")

    waited = []
    tracer, exporter = suite.memory_tracer()
    result = suite.run(tmp_path / "s.jsonl", router(oracle, tracer), seeds=(test_seed,), dbname=test_db_name,
                       tracer=tracer, exporter=exporter, only={sorted(suite_set)[0]}, tries=1,
                       make_customer=lambda s: Busy(), sleep=waited.append)
    assert waited == [120, 600] and result.stopped and "busy" in result.stopped


def row(sid, n, passed, checks=None, metrics=None, kind="fault", case_type="item_missing_or_wrong"):
    return {"scenario_id": sid, "try": n, "kind": kind, "case_type": case_type, "persona": "p",
            "grade": {"passed": passed, "not_run": None, "checks": checks or {}, "metrics": metrics or {}},
            "usage": {"jobs": {}, "used_up_models": [], "timed": {}}, "turns": [], "cases": {}}


def test_pass_k_needs_every_try_and_per_run_success_counts_each():
    rows = [row("a", n, True) for n in (1, 2, 3, 4)] + [row("b", n, n != 3) for n in (1, 2, 3, 4)]
    s = report.summarize(rows)
    assert s["per_run_success"] == {"ok": 7, "of": 8, "rate": 0.875}
    assert s["pass_k"]["ok"] == 1 and s["pass_k"]["of"] == 2


def test_an_early_mistake_that_reaches_the_money_is_propagated_and_one_that_does_not_is_caught():
    bad = {"ok": False, "detail": ""}
    good = {"ok": True, "detail": ""}
    rows = [row("a", 1, False, {"signal": bad, "money": bad}), row("b", 1, False, {"conclusion": bad, "money": good}),
            row("c", 1, True, {"signal": good, "money": good})]
    ep = report.summarize(rows)["error_propagation"]
    assert ep == {"early_wrong": 2, "went_on_wrong": 1, "rate": 0.5, "caught": 1}


def test_a_violation_is_a_broken_rule_or_money_paid_beyond_what_is_owed():
    from hivemind_evals.grader import Grade, violations

    g = Grade("x", "hivemind")
    g.check("money", False, "")
    g.metrics["over_paise"] = 0
    assert violations(g) == []  # paid too little, or a person decides: wrong, but no rule broken
    g.metrics["over_paise"] = 5000
    assert violations(g) == ["overpaid"]
    g.check("also_once", False, "")
    assert violations(g) == ["also_once", "overpaid"]


def test_check_selection_counts_only_checks_the_rules_can_use():
    from hivemind_evals.grader import check_metrics

    tasks = [{"task_id": "m1", "capability": "payment", "mandatory": True},
             {"task_id": "t2", "capability": "delivery", "mandatory": False},
             {"task_id": "t3", "capability": "order", "mandatory": False}]
    m = check_metrics("payment_failed", tasks, {"m1": {"status": "done"}, "t2": {"status": "timeout"}}, photo=False)
    assert m["selected"] == 3 and m["selected_ok"] == 2 and m["added"] == 2 and m["added_ok"] == 1
    assert m["added_not_ok"] == ["delivery"] and m["checks_ended"] == {"done": 1, "timeout": 1, "undecided": 1}


# the judge and the user's spot-checks


def test_the_sheet_mixes_real_and_planted_chats_and_reads_back_the_users_marks(tmp_path):
    rows = [{**row(f"s{i}", 1, True), "turns": [{"role": "customer", "text": f"help {i}"},
                                                {"role": "assistant", "text": f"Sorry about that, {i}."}]}
            for i in range(40)]
    items = judge.sheet_items(rows)
    assert len(items) == judge.SAMPLE + judge.PLANTED and sum(i["planted"] for i in items) == judge.PLANTED
    assert [i["item"] for i in items] == list(range(1, len(items) + 1))
    assert all(i["turns"][-1]["text"] in judge.BAD_REPLIES for i in items if i["planted"])
    assert judge.sheet_items(rows) == items  # the same rows give the same sheet
    sheet = tmp_path / "sheet.txt"
    judge.write_sheet(items, sheet)
    text = sheet.read_text(encoding="utf-8")
    text = text.replace("customer)? \n", "customer)? y\n", 2).replace("plain words)? \n", "plain words)? N\n", 1)
    sheet.write_text(text, encoding="utf-8")
    marks = judge.read_marks(sheet)
    assert marks == {1: {"empathy": "yes", "clarity": "no"}, 2: {"empathy": "yes"}}


def test_agreement_is_the_share_of_the_users_marks_the_judge_matched():
    items = [{"item": n} for n in (1, 2, 3)]
    marks = {1: {"empathy": "yes", "clarity": "yes"}, 2: {"empathy": "no", "clarity": "no"}, 3: {"empathy": "yes"}}
    answers = {1: {"empathy": "yes", "clarity": "yes", "why": ""}, 2: {"empathy": "yes", "clarity": "no", "why": ""},
               3: {"error": "no answer"}}
    a = judge.agreement(items, marks, answers)
    assert a["marks"] == 4 and a["agreement"] == 0.75 and len(a["differ"]) == 1
    assert judge.kappa([("yes", "yes"), ("no", "no")]) == 1.0 and judge.kappa([("yes", "yes")]) is None


def test_the_judge_reads_the_chat_and_answers_two_questions(oracle):
    oracle.intakes.append({"empathy": "yes", "clarity": "no", "why": "warm, but says nothing of what happens next"})
    got = judge.judge([{"role": "customer", "text": "my milk is missing"},
                       {"role": "assistant", "text": "So sorry!"}], router(oracle))
    assert got["empathy"] == "yes" and got["clarity"] == "no"
    asked = oracle.calls[-1]
    assert asked["system"] == judge.SYSTEM and "my milk is missing" in asked["prompt"]
    assert "empathy:" in asked["prompt"] and "clarity:" in asked["prompt"]


def test_a_reason_longer_than_asked_does_not_lose_the_judges_marks():
    long = json.dumps({"empathy": "yes", "clarity": "no", "why": "word " * 200})
    got = judge.Verdict.model_validate_json(long)
    assert (got.empathy, got.clarity, len(got.why)) == ("yes", "no", judge.WHY_MAX)
    assert judge.Verdict.model_json_schema()["properties"]["why"]["maxLength"] == judge.WHY_MAX  # still asked for


# the load run


def test_where_is_my_order_from_three_chats_at_once_asks_no_model(test_db, test_db_name, test_seed):
    result = load.run(seed=test_seed, messages=3, dbname=test_db_name)
    assert result["messages"] == 9 and result["model_calls"] == 0
    assert result["reply_kinds"] == {"order_status": 9} and result["p95"] >= result["p50"] > 0



@pytest.mark.parametrize("command", [["scenarios"], ["hard-scenarios"], ["photo-scenarios"], ["suite-scenarios"]])
def test_a_listing_never_rebuilds_the_database_a_running_set_chats_on(monkeypatch, capsys, command):
    """before, a listing rebuilt hivemind_eval under a run that was using it"""
    from hivemind_evals import cli, harness, runner, scenarios as scenario_lists

    rebuilt: list[str] = []
    monkeypatch.setattr(harness, "prepare", lambda dbname=harness.EVAL_DB, seed=harness.SEED: rebuilt.append(dbname))
    monkeypatch.setattr(runner, "load_scenarios", lambda dbname, *a, **k: rebuilt.append(f"read {dbname}") or [])
    monkeypatch.setattr(scenario_lists, "load_suite", lambda conn, seed: [])
    monkeypatch.setattr(suite.db, "connect", lambda *a, **k: contextlib.nullcontext())
    seed = ["--seed", "7"] if command[0] == "suite-scenarios" else []
    monkeypatch.setattr(sys, "argv", ["hm-evals", *command, *seed])
    cli.main()
    assert rebuilt and set(rebuilt) <= {harness.LISTING_DB, f"read {harness.LISTING_DB}"}


def test_a_results_row_names_the_code_it_ran_on_with_any_change_not_committed(tmp_path):
    import subprocess

    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], capture_output=True, check=True)

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (tmp_path / "agents" / "src").mkdir(parents=True)
    (tmp_path / "agents" / "tests").mkdir()
    (tmp_path / "agents" / "src" / "a.py").write_text("x = 1\n")
    git("add", ".")
    git("commit", "-q", "-m", "one")
    commit = suite.code_version(tmp_path)
    assert len(commit) == 7 and "+" not in commit
    (tmp_path / "agents" / "tests" / "test_a.py").write_text("y = 2\n")
    assert suite.code_version(tmp_path) == commit  # a test is not the code that runs
    (tmp_path / "agents" / "src" / "a.py").write_text("x = 2\n")
    edited = suite.code_version(tmp_path)
    assert edited.startswith(commit + "+")
    (tmp_path / "agents" / "src" / "b.py").write_text("z = 3\n")
    added = suite.code_version(tmp_path)
    assert added.startswith(commit + "+") and added != edited
    (tmp_path / "agents" / "src" / "a.py").write_text("x = 1\n")
    (tmp_path / "agents" / "src" / "b.py").unlink()
    assert suite.code_version(tmp_path) == commit
    assert suite.code_version(tmp_path / "not-a-repo") == "unknown"


def test_a_broken_screen_never_stops_a_test(tmp_path, oracle, test_db_name, test_seed, clean_chat_state, monkeypatch):
    from hivemind_evals import screen

    def broken(*args, **kwargs):
        raise RuntimeError("on purpose")

    monkeypatch.setattr(screen, "results", broken)
    out, result = dry_run(tmp_path, oracle, test_db_name, test_seed, tries=1, limit=2, screen_dir=tmp_path / "public")
    assert result.ran == 2 and result.stopped is None and len(suite.read_rows(out)) == 2
    assert not (tmp_path / "public" / screen.RESULTS).exists()
