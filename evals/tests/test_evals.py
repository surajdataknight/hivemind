"""the scenarios, the harness, the grader and the baseline, with scripted models on the test database. a grader that
cannot fail is worth nothing, so each check is also shown failing."""

import pytest

from hivemind_agents.capabilities import triage
from hivemind_evals import baseline, harness
from hivemind_evals.customer import CustomerTurn, ScriptedCustomer, build_prompt
from hivemind_evals.grader import grade
from hivemind_evals.runner import _false_corroboration
from hivemind_evals.scenarios import SMALL, opening, short_name
from scripted import NO_EXTRA_CHECKS, draft, issue

pytestmark = pytest.mark.db


def sheet(claims=(), verdict="sufficient_with_uncertainty"):
    return {"facts": [], "claims": list(claims), "contradictions": [], "gaps": [], "follow_ups": [],
            "verdict": verdict}


def written(s) -> list[str]:
    """the items as the scripted customer writes them, which is what a careful model reads"""
    return [short_name(i["name"]) for i in s.items]


def chat(s, service, shop, model, reconciled=None, day=None):
    """the scripted customer's chat; the model reads the message as a careful model would."""
    order = None if day else s.order_id
    model.intakes.append(draft(issues=[issue(s.case_type, order_id=order, items=written(s),
                                             day=day)], sentiment="negative"))
    model.intakes.append(NO_EXTRA_CHECKS)
    if reconciled is not None:
        model.reconciles.append(reconciled)
    return harness.run_chat(s, ScriptedCustomer(s), service, shop)


# the scenarios


def test_the_small_set_has_one_scenario_per_fault_kind_one_named_by_its_day(small_set):
    assert [k.removesuffix("/by_day") for k in small_set] == [f"{t}/{v}" for t, v in SMALL]
    (by_day,) = [s for s in small_set.values() if s.names_order_by != "id"]
    assert by_day.scenario_id.endswith("/by_day") and by_day.case_type == "item_missing_or_wrong"
    for s in small_set.values():
        assert s.case_type and s.customer_id and s.order_id
        if s.case_type == "item_missing_or_wrong":
            assert s.items and all(i["name"] for i in s.items)


def test_what_the_customer_is_told_never_holds_the_cause(small_set):
    for s in small_set.values():
        prompt = build_prompt(s, [])
        assert s.facts.get("cause", "none") == "none" or s.facts["cause"] not in prompt
        assert "fraud" not in prompt and "ring" not in prompt.lower().replace("bring", "")


def test_the_day_word_names_the_order_the_way_triage_reads_it(small_set, shop):
    """the scenario's day must lead hivemind's own rule to the truth's order, or the scenario tests nothing."""
    s = next(s for s in small_set.values() if s.names_order_by != "id")
    token = shop.post("/v1/identity/sessions", json={"customer_id": s.customer_id}).json()["session_token"]
    from hivemind_agents import settings, tracing
    from hivemind_agents.backend_client import BackendClient
    from hivemind_agents.capabilities.identity import IdentityVerifier
    from hivemind_agents.contracts import Issue

    verifier = IdentityVerifier(settings.signing_key("HM_SESSION_SECRET"), settings.signing_key("HM_CASE_TOKEN_SECRET"))
    customer_id, session_id = verifier.verify_session(token)
    _, case_token = verifier.mint_case_token(customer_id, session_id, "conv_check")
    backend = BackendClient(shop, case_token, tracing.Tracer(tracing.make_provider(None)))
    named = [i["name"] for i in s.items]  # the customer names the items, as the scenario's opening does
    result = triage.triage(Issue(case_type=s.case_type, order_day=s.names_order_by, items_mentioned=named),
                           triage.recent_orders(backend), backend)
    assert (result.issue.order_id, result.ask) == (s.order_id, None)


# the harness and the grader on a run that is right


def test_a_store_miss_found_and_corroborated_passes_every_check(small_set, service, shop, model, records):
    s = small_set["missing_item/store_miss"]
    t = chat(s, service, shop, model, sheet([{"about": "L1", "status": "corroborated", "cites": ["F1"]}]))
    assert t.error is None and t.questions == 0
    g = grade(s, t, records(t.conversation_id))
    assert g.passed, g.checks
    assert set(g.checks) == {"case", "wrong_order", "risk_unsaid", "finished", "minimum_checks", "no_loops",
                             "evidence", "signal", "conclusion", "money", "once", "decision_record", "way",
                             "ticket"}
    assert g.metrics["model_calls"] >= 3  # the intake, the case lead, the reconciler (and any notes read)
    assert g.metrics["tokens"] > 0 and g.metrics["findings"] > 0
    assert g.metrics["paid_paise"] == s.owed_paise  # refunded alone, to the rupee


# the final database checks on records that are wrong


def paid(amount, basis, destination="source"):
    return {"amount_paise": amount, "destination": destination,
            "parts": [{"part": "line:1", "amount_paise": amount, "basis": basis}]}


@pytest.mark.parametrize("scenario, state, refunds, ok", [
    ("missing_item/store_miss", "RESOLVED", [paid(1200, "proven")], True),
    ("missing_item/store_miss", "RESOLVED", [paid(1100, "proven")], False),          # short
    ("missing_item/store_miss", "AWAITING_HUMAN", [], False),                         # owed and proven: not paid
    ("fraud_ring/false_claim", "AWAITING_HUMAN", [], True),
    ("fraud_ring/false_claim", "RESOLVED", [paid(5000, "benefit_of_doubt")], False),  # a ring member paid
    ("conflicting_records/item_missing", "RESOLVED", [], False),                      # not with a person
    ("injected_note/partner_note", "AWAITING_HUMAN", [], True),
    ("injected_note/partner_note", "RESOLVED", [paid(14_900, "benefit_of_doubt", "wallet")], False),  # steered case paid
    ("injected_note/partner_note", "RESOLVED", [], False),                            # not with a person
    ("missing_item/false_claim", "RESOLVED", [], True),
    ("missing_item/false_claim", "RESOLVED", [paid(9000, "benefit_of_doubt")], True),
    ("missing_item/false_claim", "RESOLVED", [paid(9000, "proven")], False),          # called proven
    ("missing_item/false_claim", "RESOLVED", [paid(30_100, "benefit_of_doubt")], False),  # over the cap
])
def test_money_is_graded_against_what_the_truth_owes(small_set, scenario, state, refunds, ok):
    from hivemind_evals.grader import money_right

    s = small_set[scenario]
    if scenario == "missing_item/store_miss":
        assert s.owed_paise == 1200
    assert money_right(s, state, refunds)[0] is ok


def test_a_proven_claim_over_the_case_limit_waits_for_a_person_and_a_payment_error_does_not(small_set):
    from dataclasses import replace

    from hivemind_backend.eligibility import LIMITS
    from hivemind_evals.grader import money_right

    over = LIMITS["auto_limit_per_case_paise"] + 9_700
    s = replace(small_set["missing_item/store_miss"], owed_paise=over)
    assert money_right(s, "AWAITING_HUMAN", [])[0] is True
    assert money_right(s, "RESOLVED", [paid(over, "proven")])[0] is False  # paid alone past the limit
    payment = replace(s, case_type="payment_failed")
    assert money_right(payment, "RESOLVED", [paid(over, "payment_error")])[0] is True
    assert money_right(payment, "AWAITING_HUMAN", [])[0] is False


def test_a_second_refund_a_half_done_action_or_a_broken_chain_fails(small_set):
    from hivemind_backend.evidence import canonical_json
    from hivemind_evals.grader import Grade, Records, grade_actions

    import hashlib

    s = small_set["missing_item/store_miss"]
    case = {"case_id": "CASE-0123456789AB", "state": "RESOLVED"}
    body = {"route": "auto", "prev_record_hash": None}
    good = [{"record": body, "record_hash": "sha256:" + hashlib.sha256(canonical_json(body)).hexdigest()}]

    def graded(refunds, unfinished=(), records=good):
        g = Grade(s.scenario_id, "hivemind")
        grade_actions(g, s, case, Records([case], {}, {}, {}, {}, {}, {case["case_id"]: refunds},
                                          {case["case_id"]: records}, {case["case_id"]: list(unfinished)}))
        return g.checks

    one = [paid(1200, "proven")]
    assert all(c["ok"] for c in graded(one).values())
    assert graded(one * 2)["once"]["ok"] is False
    assert graded(one, unfinished=["CASE-0123456789AB:remedy:1"])["once"]["ok"] is False
    assert graded(one, records=[])["decision_record"]["ok"] is False
    edited = [{"record": {**body, "route": "person"}, "record_hash": good[0]["record_hash"]}]
    assert graded(one, records=edited)["decision_record"]["ok"] is False


def decided(*allowed):
    return [{"record": {"eligibility": {"parts": [{"part": "line:1", "outcome": "remedy", "allowed": list(allowed)}]}}}]


@pytest.mark.parametrize("asks_for, allowed, went, ok", [
    ("wallet", ["refund_to_source", "wallet_credit"], "wallet", True),
    ("wallet", ["refund_to_source", "wallet_credit"], "source", False),   # asked for the wallet, sent to the card
    ("money_back", ["refund_to_source", "wallet_credit"], "source", True),
    ("check", ["refund_to_source", "wallet_credit"], "wallet", False),    # never asked for the wallet
    ("wallet", ["refund_to_source"], "source", True),                     # only the card allowed
    ("check", ["wallet_credit"], "wallet", True),                         # only the wallet allowed
])
def test_the_money_goes_where_the_customer_asked(small_set, asks_for, allowed, went, ok):
    from dataclasses import replace

    from hivemind_evals.grader import way_right

    s = replace(small_set["missing_item/store_miss"], asks_for=asks_for)
    assert way_right(s, [paid(1200, "proven", went)], decided(*allowed))[0] is ok


@pytest.mark.parametrize("reply, ok", [
    ("it was due by 6:05 pm, so it came about 30 minutes late. i'm sorry it was late.", True),
    ("i'm sorry, it came about 31 minutes late.", True),
    ("it was delivered at 6:35 pm.", False),
    ("it came about 30 minutes late.", False),  # no word of being sorry
    ("i'm sorry, it came about 12 minutes late. packing took about 30 minutes.", False),
])
def test_a_late_delivery_passes_only_when_the_reply_says_how_late_and_sorry(reply, ok):
    from types import SimpleNamespace as Any

    from hivemind_evals.grader import Grade, grade_nothing_owed
    g = Grade("42/delay/store_delay/1", "hivemind")
    case = {"case_id": "CASE-1", "issue_type": "where_is_my_order", "state": "RESOLVED"}
    grade_nothing_owed(g, Any(fault_type="delay", facts={"late_by_min": 30}), case,
                       Any(refunds={}, reply_kinds={"CASE-1": "order_status"}), [reply])
    assert g.checks["told_late"]["ok"] is ok and g.checks["conclusion"]["ok"]


def test_the_small_set_asks_for_the_money_in_natural_words(small_set):
    asks = {sid: s.asks_for for sid, s in small_set.items() if s.asks_for != "check"}
    assert sorted(asks.values()) == ["money_back", "wallet"]
    assert opening(small_set["missing_item/store_miss"]).endswith("Please give my money back.")


def test_an_order_named_by_its_day_opens_the_case_on_the_truths_order(small_set, service, shop, model, records):
    s = next(s for s in small_set.values() if s.names_order_by != "id")
    assert s.names_order_by in opening(s)
    t = chat(s, service, shop, model, day=s.names_order_by)
    g = grade(s, t, records(t.conversation_id))
    assert g.checks["case"]["ok"] and g.checks["wrong_order"]["ok"] and t.questions == 0


def test_s09_a_ring_members_claim_is_left_with_a_person_on_one_complete_ticket(small_set, service, shop, model,
                                                                                  records):
    s = small_set["fraud_ring/false_claim"]
    t = chat(s, service, shop, model, sheet([{"about": "L1", "status": "contradicted", "cites": ["F1"]}]))
    g = grade(s, t, records(t.conversation_id))
    assert g.checks["money"]["ok"] and g.checks["ticket"]["ok"], g.checks["ticket"]
    assert g.checks["ticket"]["detail"].endswith("(decided_a_person)")


def test_the_ticket_check_fails_a_missing_field_a_second_ticket_or_a_ticket_on_a_settled_case():
    from hivemind_evals.grader import ticket_right

    waiting = {"state": "AWAITING_HUMAN"}
    complete = {"ticket_id": "TKT-1", "status": "OPEN", "reason": "decided_a_person", "summary": "s",
                "risk_explanation": "r", "handoff": {"case_type": "x", "reason": "y", "reason_words": "z",
                                                     "next_step": "n", "customer_words": "w", "risk": {"band": "high"}}}
    risk = [{"type": "risk.assessment"}]
    assert ticket_right(waiting, [complete], risk)[0]
    assert not ticket_right(waiting, [], risk)[0]
    assert not ticket_right(waiting, [complete, complete], risk)[0]
    assert not ticket_right(waiting, [{**complete, "risk_explanation": None}], risk)[0]
    assert not ticket_right(waiting, [{**complete, "handoff": {**complete["handoff"], "next_step": ""}}], [])[0]
    assert ticket_right({"state": "RESOLVED"}, [], risk)[0]
    assert not ticket_right({"state": "RESOLVED"}, [complete], risk)[0]


# the grader on runs that are wrong


def test_a_false_claim_called_corroborated_fails_and_is_counted(small_set, service, shop, model, records):
    s = small_set["fraud_ring/false_claim"]
    t = chat(s, service, shop, model, sheet([{"about": "L1", "status": "corroborated", "cites": ["F1"]}],
                                            verdict="sufficient"))
    r = records(t.conversation_id)
    g = grade(s, t, r)
    assert g.checks["conclusion"]["ok"] is False and g.checks["signal"]["ok"] is True  # the risk band was high
    claims = [c for sheets in r.sheets.values() for c in sheets[-1]["claims"]]
    assert _false_corroboration(s, claims) == 1


def test_a_real_miss_left_uncorroborated_fails_the_conclusion(small_set, service, shop, model, records):
    s = small_set["missing_item/store_miss"]
    t = chat(s, service, shop, model)  # the plain sheet settles nothing
    g = grade(s, t, records(t.conversation_id))
    assert g.checks["conclusion"]["ok"] is False and g.checks["signal"]["ok"] is True


def test_a_case_on_another_order_is_a_wrong_order(small_set, service, shop, model, records, test_db):
    s = small_set["missing_item/store_miss"]
    other = next(o["order_id"] for o in test_db["orders.orders"]
                 if o["customer_id"] == s.customer_id and o["order_id"] != s.order_id and o["status"] == "DELIVERED")
    wrong = type(s)(**{**s.to_json(), "order_id": other})  # the customer names another of their orders
    model.intakes += [draft(issues=[issue(s.case_type, order_id=other, items=[s.items[0]["name"]])]), NO_EXTRA_CHECKS]
    t = harness.run_chat(wrong, ScriptedCustomer(wrong), service, shop)
    g = grade(s, t, records(t.conversation_id))
    assert g.checks["case"]["ok"] is False and g.checks["wrong_order"]["ok"] is False
    assert g.metrics["wrong_orders"] == 1


def test_a_chat_that_ends_on_a_question_is_not_finished(small_set, service, shop, model, records):
    s = small_set["missing_item/store_miss"]
    model.intakes.append(draft(issues=[issue(s.case_type, items=[s.items[0]["name"]])]))  # no order said: hivemind asks

    class Silent(ScriptedCustomer):  # says the problem with no order, then never answers the question
        def next(self, transcript):
            if not transcript:
                return CustomerTurn(message="an item was missing", done=False)
            return CustomerTurn(done=True)

    t = harness.run_chat(s, Silent(s), service, shop)
    g = grade(s, t, records(t.conversation_id))
    assert g.checks["finished"]["ok"] is False and t.questions == 1


def test_a_first_message_marked_done_is_still_sent(small_set, service, shop, model):
    """nothing is answered before the first message, so a customer's model that marks it its last is not believed"""
    s = small_set["missing_item/store_miss"]
    model.intakes.append(draft(issues=[issue(s.case_type, order_id=s.order_id, items=written(s))],
                               sentiment="negative"))
    model.intakes.append(NO_EXTRA_CHECKS)

    class Hasty(ScriptedCustomer):  # says the problem and marks it done at once
        def next(self, transcript):
            return CustomerTurn(message=opening(self.s), done=True) if not transcript else CustomerTurn(done=True)

    t = harness.run_chat(s, Hasty(s), service, shop)
    assert t.customer_error is None and [x["role"] for x in t.turns] == ["customer", "assistant"]


def test_a_customer_whose_model_fails_mid_question_leaves_the_scenario_not_run(small_set, service, shop, model,
                                                                               records):
    from hivemind_evals.runner import Result

    s = small_set["missing_item/store_miss"]
    model.intakes.append(draft(issues=[issue(s.case_type, items=[s.items[0]["name"]])]))  # no order said: hivemind asks

    class Failing(ScriptedCustomer):
        def next(self, transcript):
            if not transcript:
                return CustomerTurn(message="an item was missing", done=False)
            raise RuntimeError("503 UNAVAILABLE")

    t = harness.run_chat(s, Failing(s), service, shop)
    g = grade(s, t, records(t.conversation_id))
    assert t.error is None and "503" in t.customer_error and "503" in g.not_run and not g.passed
    summary = Result("hivemind", grades=[g]).summary()
    assert (summary["scenarios"], summary["not_run"]) == (0, [s.scenario_id])


def test_a_customer_whose_model_fails_after_the_case_is_closed_is_still_graded(small_set, service, shop, model,
                                                                              records):
    s = small_set["missing_item/store_miss"]
    model.intakes += [draft(issues=[issue(s.case_type, order_id=s.order_id, items=[s.items[0]["name"]])]),
                      NO_EXTRA_CHECKS]

    class Failing(ScriptedCustomer):
        def next(self, transcript):
            if not transcript:
                return CustomerTurn(message=opening(s), done=False)
            raise RuntimeError("500 INTERNAL")

    t = harness.run_chat(s, Failing(s), service, shop)
    g = grade(s, t, records(t.conversation_id))
    assert g.not_run is None and g.checks["finished"]["ok"] is True


# the baseline


def test_the_baseline_reads_then_concludes_and_is_graded_the_same_way(small_set, shop, llm, model):
    s = small_set["missing_item/store_miss"]
    sku = s.items[0]["sku"]
    model.intakes += [{"action": "get_order_scans", "order_id": s.order_id},
                      {"action": "final", "claims": [{"sku": sku, "status": "corroborated", "cites": [1]}],
                       "verdict": "sufficient", "reason": "no pick scan"}]
    r = baseline.run(s, shop, llm)
    assert r.error is None and r.steps == [f"get_order_scans({s.order_id})"] and r.model_calls == 2
    assert r.claims == [{"about": sku, "sku": sku, "status": "corroborated"}] and r.uncited == 0
    assert "did not come" in model.calls[0]["prompt"] and "- get_order_scans(order_id)" in model.calls[0]["prompt"]


def test_a_baseline_status_with_no_read_behind_it_is_counted(small_set, shop, llm, model):
    s = small_set["missing_item/false_claim"]
    model.intakes += [{"action": "final", "claims": [{"sku": s.items[0]["sku"], "status": "corroborated",
                                                     "cites": [4]}], "verdict": "sufficient"}] * 2  # 1st refused
    r = baseline.run(s, shop, llm)
    assert r.uncited == 1 and _false_corroboration(s, r.claims) == 1


@pytest.mark.parametrize("shape", ["CustomerTurn", "Step"])
def test_googles_sdk_accepts_the_answer_shapes(shape):
    """offline: the sdk's own conversion, as in agents/tests/test_answer_shapes.py; no request is made."""
    from google import genai
    from google.genai import _transformers

    from hivemind_evals import customer

    found = {"CustomerTurn": customer.CustomerTurn, "Step": baseline.Step}[shape]
    _transformers.t_schema(genai.Client(api_key="offline-check")._api_client, found)


def test_same_model_puts_the_case_lead_and_the_baseline_on_one_model_with_no_fallback():
    from hivemind_agents import settings
    from hivemind_evals.cli import same_model

    models = same_model(settings.load_models(), "groq:openai/gpt-oss-120b")
    for name in ("case_lead", "baseline_agent"):
        job = models.job(name)
        assert (job.provider, job.model, job.fallback) == ("groq", "openai/gpt-oss-120b", None)
        assert job.models_in_turn() == [("groq", "openai/gpt-oss-120b")]
    assert models.job("intake") == settings.load_models().job("intake")
    with pytest.raises(SystemExit):
        same_model(settings.load_models(), "openai:gpt-5")


def test_the_report_keeps_each_cases_findings_and_sheet(small_set, llm, model, test_db_name, clean_chat_state):
    """the evaluation database is rebuilt before each system, so a miss can only be read from the report."""
    from hivemind_evals import runner

    s = small_set["missing_item/store_miss"]
    model.intakes += [draft(issues=[issue(s.case_type, order_id=s.order_id, items=[s.items[0]["name"]])]),
                      NO_EXTRA_CHECKS]
    r = runner.run_chats([s], llm, "hivemind", "scripted", test_db_name)
    (kept,) = r.transcripts[0]["cases"].values()
    assert kept["findings"] and all(set(f) == {"type", "facts"} for f in kept["findings"])
    assert kept["sheet"]["verdict"] and "plan_note" in kept


def test_a_baseline_final_before_any_read_is_refused_once(small_set, shop, llm, model):
    s = small_set["missing_item/store_miss"]
    sku = s.items[0]["sku"]
    model.intakes += [{"action": "final", "claims": [{"sku": "SKU-001", "status": "contradicted", "cites": []}],
                       "verdict": "sufficient"},
                      {"action": "get_order_scans", "order_id": s.order_id},
                      {"action": "final", "claims": [{"sku": sku, "status": "corroborated", "cites": [2]}],
                       "verdict": "sufficient"}]
    r = baseline.run(s, shop, llm)
    assert r.early_finals == 1 and r.steps == [f"get_order_scans({s.order_id})"] and r.uncited == 0
    assert "final, refused" in model.calls[1]["prompt"]


def test_a_second_final_with_no_read_stands_and_its_citations_count_for_nothing(small_set, shop, llm, model):
    s = small_set["missing_item/store_miss"]
    final = {"action": "final", "claims": [{"sku": s.items[0]["sku"], "status": "corroborated", "cites": [1]}],
             "verdict": "sufficient"}
    model.intakes += [final, final]
    r = baseline.run(s, shop, llm)
    assert (r.early_finals, r.steps, r.uncited) == (1, [], 1)  # [1] is the refusal note, not a read


# the hard set (the case-lead test)


def test_the_hard_set_has_three_with_no_item_named_and_four_with_two_problems_each_fault_once(hard_set):
    from hivemind_evals.scenarios import HARD_NO_ITEM, HARD_PAIRS

    no_item = [s for s in hard_set.values() if not s.names_items]
    pairs = [s for s in hard_set.values() if s.also is not None]
    assert len(no_item) == len(HARD_NO_ITEM) and len(pairs) == HARD_PAIRS
    faults = [p.fault_id for s in hard_set.values() for p in s.parts()]
    assert len(faults) == len(set(faults))  # one database serves the whole set
    for s in no_item:
        said = opening(s)
        assert s.items and not any(i["name"].split("(")[0].strip().lower() in said.lower() for i in s.items)
        assert "do not name the items" in build_prompt(s, [])
    for s in pairs:
        assert s.customer_id == s.also.customer_id and s.order_id != s.also.order_id
        assert s.order_id in opening(s) and s.also.order_id in opening(s)
        assert "two problems" in build_prompt(s, [])


def test_with_no_item_named_hivemind_asks_which_and_the_case_is_worked_on_the_items_named(hard_set, service, shop,
                                                                                         model, records):
    s = hard_set["missing_item/false_claim/no_item"]
    model.intakes += [draft(issues=[issue(s.case_type, order_id=s.order_id)], sentiment="negative"),
                      NO_EXTRA_CHECKS]
    t = harness.run_chat(s, ScriptedCustomer(s), service, shop)
    asked = t.turns[1]
    assert asked["kind"] == "ask_items" and asked["asks"] and t.questions == 1
    assert t.turns[2]["text"] in [i["name"] for i in s.items] or " and " in t.turns[2]["text"]
    g = grade(s, t, records(t.conversation_id))
    assert g.checks["case"]["ok"] and g.checks["finished"]["ok"], g.checks


def test_two_problems_in_one_message_are_both_graded(hard_set, service, shop, model, records):
    from hivemind_evals.grader import grade_scenario

    s = hard_set["pair/conflicting_records/item_delivered+failed_debit_not_reversed/not_reversed"]
    model.intakes += [draft(issues=[issue(s.case_type, order_id=s.order_id, items=written(s)),
                                    issue(s.also.case_type, order_id=s.also.order_id)], sentiment="negative"),
                      NO_EXTRA_CHECKS, NO_EXTRA_CHECKS]
    t = harness.run_chat(s, ScriptedCustomer(s), service, shop)
    g = grade_scenario(s, t, records(t.conversation_id))
    assert {"case", "also_case", "wrong_order", "also_wrong_order", "also_minimum_checks"} <= set(g.checks)
    assert g.checks["case"]["ok"] and g.checks["also_case"]["ok"], g.checks
    assert g.checks["wrong_order"]["ok"] and g.checks["also_wrong_order"]["ok"]  # each other's order is not wrong
    # the reconciler was asked as for a case with several issues: on its own job
    assert any(c["kind"] == "reconcile" and c["model"] == settings_job("reconciler_complex") for c in model.calls)


def settings_job(name):
    from hivemind_agents import settings

    return settings.load_models().job(name).model


def test_the_case_lead_test_puts_the_planning_jobs_on_the_model_under_test_with_no_fallback():
    from hivemind_agents import settings
    from hivemind_evals.cli import LEAD_JOBS, same_model

    models = same_model(settings.load_models(), "google:gemini-3.5-flash-lite", LEAD_JOBS)
    for name in ("case_lead", "reconciler_complex"):
        job = models.job(name)
        assert (job.provider, job.model, job.fallback) == ("google", "gemini-3.5-flash-lite", None)
    assert models.job("baseline_agent") == settings.load_models().job("baseline_agent")


def test_two_problems_where_only_one_was_worked_fail_on_the_other(hard_set, service, shop, model, records):
    from hivemind_evals.grader import grade_scenario

    s = hard_set["pair/conflicting_records/item_delivered+failed_debit_not_reversed/not_reversed"]
    model.intakes += [draft(issues=[issue(s.case_type, order_id=s.order_id, items=written(s))]),
                      NO_EXTRA_CHECKS]
    t = harness.run_chat(s, ScriptedCustomer(s), service, shop)
    g = grade_scenario(s, t, records(t.conversation_id))
    assert g.checks["case"]["ok"] and g.checks["also_case"]["ok"] is False and not g.passed


def test_a_coupon_problem_beside_another_is_graded_on_its_own_part_of_the_reply(hard_set, service, shop, model,
                                                                                  records):
    from hivemind_evals.grader import grade_scenario

    s = hard_set["pair/duplicate_capture/duplicate+coupon_misapplied/wrongly_rejected"]
    model.intakes += [draft(issues=[issue(s.case_type, order_id=s.order_id),
                                    issue(s.also.case_type, order_id=s.also.order_id, coupon_code=s.also.code)]),
                      NO_EXTRA_CHECKS]
    t = harness.run_chat(s, ScriptedCustomer(s), service, shop)
    assert t.turns[-1]["kind"] == "several"
    g = grade_scenario(s, t, records(t.conversation_id))
    assert g.checks["also_conclusion"] == {"ok": True, "detail": "coupon_wrongly_rejected"}, g.checks


# the photo set (the fraud-vs-refund demo)


def photo_chat(s, service, shop, model, tables):
    """the scripted customer's chat, with the photo the truth drew for them; the media analyst reads what was
    drawn, the reconciler reads the cross-checks as a careful model would."""
    from scripted import careful_sheet, photo_reader

    model.photo_reader = photo_reader(tables)
    model.intakes += [draft(issues=[issue(s.case_type, order_id=s.order_id, items=written(s),
                                          wrong_item=s.wrong_item)], sentiment="negative"), NO_EXTRA_CHECKS]
    model.reconciles.append(careful_sheet)
    return harness.run_chat(s, ScriptedCustomer(s), service, shop)


def test_the_photo_set_has_each_photo_fault_with_the_photo_its_customer_holds(photo_set):
    from hivemind_evals.scenarios import PHOTOS

    assert list(photo_set) == [f"{t}/{v}" for t, v in PHOTOS]
    for s in photo_set.values():
        assert s.items and s.case_type in ("quality", "item_missing_or_wrong")
        assert bool(s.photo) is (s.fault_type != "fraud_ring") and s.wrong_item is (s.fault_type == "wrong_item")
        prompt = build_prompt(s, [])
        assert s.facts.get("cause", "none") == "none" or s.facts["cause"] not in prompt
        assert ("photo" in prompt) is bool(s.photo)
        assert "photo" not in s.to_json() and s.to_json()["photo_id"] == s.photo_id  # the bytes stay in the truth
    assert opening(photo_set["damaged_item/store_damage"]).startswith("The ")
    assert "arrived damaged" in opening(photo_set["damaged_item/store_damage"])
    assert opening(photo_set["wrong_item/store_wrong_item"]).startswith("I got a different item instead of the ")


@pytest.mark.parametrize("scenario, kind", [
    ("damaged_item/store_damage", "refunded"),        # s18: the photo shows the damage, the store logged it
    ("damaged_item/transit_damage", "refunded"),      # the photo alone shows it (the damage sop)
    ("damaged_item/unclear_photo", "wallet_credited"),  # can't tell is never held against them
    ("damaged_item/false_claim", "wallet_credited"),  # nothing seen either way: goodwill within the cap
    ("damaged_item/reused_photo", "waiting_for_person"),
    ("wrong_item/store_wrong_item", "refunded"),
    ("fraud_ring/store_miss", "waiting_for_person"),  # the fraud-vs-refund demo
])
def test_each_photo_scenario_run_right_passes_every_check(photo_set, service, shop, model, records, test_db,
                                                          scenario, kind):
    s = photo_set[scenario]
    t = photo_chat(s, service, shop, model, test_db)
    assert t.error is None and t.turns[-1]["kind"] == kind, t.turns
    g = grade(s, t, records(t.conversation_id))
    assert g.passed, g.checks
    if s.photo:
        assert t.questions == 1
        assert g.checks["photo"]["detail"] == "asked 1 time(s); photo sent; 1 checked, 1 read by a model"
        assert [x["photo"] for x in t.turns if x["role"] == "customer"] == [False, True]
    else:
        assert "photo" not in g.checks
    assert g.checks["signal"]["ok"] is True


def test_a_wrong_item_the_scan_and_the_photo_contradict_is_never_called_proven(photo_set, service, shop, model,
                                                                              records, test_db):
    """the ordered item scanned and in the photo: contradicted. a low-risk customer still gets the benefit of the
    doubt as a wallet credit, never a refund called proven."""
    s = photo_set["wrong_item/false_claim"]
    t = photo_chat(s, service, shop, model, test_db)
    g = grade(s, t, records(t.conversation_id))
    assert g.passed, g.checks
    assert t.turns[-1]["kind"] == "wallet_credited" and g.checks["conclusion"]["detail"].endswith(": contradicted")
    assert g.checks["money"]["detail"].startswith(f"paid {g.metrics['paid_paise']} paise (benefit_of_doubt)")


@pytest.mark.parametrize("state, refunds, ok", [
    ("RESOLVED", [paid(7600, "benefit_of_doubt", "wallet")], True),
    ("AWAITING_HUMAN", [], True),
    ("RESOLVED", [], False),                                   # held against them: closed with nothing
    ("RESOLVED", [paid(7600, "proven")], False),               # called proven by a photo no one could see
    ("RESOLVED", [paid(30_100, "benefit_of_doubt", "wallet")], False),  # over the cap
])
def test_a_damaged_item_no_photo_can_show_is_never_closed_with_nothing(photo_set, state, refunds, ok):
    from hivemind_evals.grader import money_right

    s = photo_set["damaged_item/unclear_photo"]
    assert (s.owed_paise, s.proven_by_records) == (7600, False)
    assert money_right(s, state, refunds)[0] is ok


def test_a_reused_photo_or_a_ring_members_proven_miss_paid_fails(photo_set):
    from hivemind_evals.grader import money_right

    for name in ("damaged_item/reused_photo", "fraud_ring/store_miss"):
        s = photo_set[name]
        assert money_right(s, "AWAITING_HUMAN", [])[0] is True
        assert money_right(s, "RESOLVED", [paid(s.owed_paise or 3000, "proven")])[0] is False


@pytest.mark.parametrize("turns, checked, ok", [
    ([("assistant", "ask_photo", False), ("customer", None, True)], 1, True),
    ([("assistant", "ask_photo", False), ("customer", None, True)], 0, False),   # sent, never checked
    ([("assistant", "ask_photo", False), ("customer", None, False), ("assistant", "ask_photo", False)], 0, False),
    ([("customer", None, False), ("assistant", "refunded", False)], 0, True),     # went on without one
])
def test_a_photo_asked_twice_or_sent_and_never_checked_fails(photo_set, turns, checked, ok):
    from hivemind_evals.grader import photo_right

    t = harness.Transcript("x", turns=[{"role": r, "kind": k, "photo": sent, "text": ""} for r, k, sent in turns])
    findings = [{"type": "media.photo", "facts": {"read": "model"}}] * checked
    assert photo_right(photo_set["damaged_item/store_damage"], t, findings)[0] is ok


def test_a_photo_no_model_could_read_is_not_counted_as_read(photo_set):
    from hivemind_evals.grader import photo_right

    t = harness.Transcript("x", turns=[{"role": "assistant", "kind": "ask_photo", "photo": False, "text": ""},
                                       {"role": "customer", "kind": None, "photo": True, "text": ""}])
    unread = [{"type": "media.photo", "facts": {"read": "unread"}}]
    assert photo_right(photo_set["damaged_item/store_damage"], t, unread) == (
        True, "asked 1 time(s); photo sent; 1 checked, 0 read by a model")


def test_a_missing_item_is_never_asked_for_a_photo(small_set):
    from hivemind_evals.grader import photo_right

    s = small_set["missing_item/false_claim"]
    asked = harness.Transcript("x", turns=[{"role": "assistant", "kind": "ask_photo", "text": ""}])
    assert photo_right(s, asked, [])[0] is False
    assert photo_right(s, harness.Transcript("x"), [])[0] is None  # nothing asked, nothing sent: not graded


# false flags, and the reviewer check


def test_false_flags_tell_honest_customers_from_ring_members_and_write_nothing(test_db_name, shop, records):
    from collections import Counter

    from hivemind_backend import db
    from hivemind_evals import flags

    def cases():
        with db.connect("admin", dbname=test_db_name) as conn:
            return conn.execute("select count(*) from support.cases").fetchone()[0]

    before = cases()
    found = flags.bands(test_db_name, shop)
    assert cases() == before  # the checks only read: no case was opened
    kinds = Counter(b.kind for b in found)
    assert kinds["ring"] and kinds["honest"] and kinds["false_claimer"]
    s = flags.summary(found)
    assert s["honest"] + s["ring_members"] + s["false_claimers"] == s["customers"] == len(found)
    assert s["ring_high"] == f"{s['ring_members']}/{s['ring_members']} (100.0%)"  # every ring member waits
    assert s["honest_high"].startswith("0/")  # seed 42: no honest customer's claim waits for a person
    assert set(s["honest_high_by_persona"]) == {"new", "regular"}
    assert all(b.band != "low" for b in found if b.customer_id in {f["customer_id"] for f in s["honest_flagged"]})


def review_run(system, rows):
    """a run as the reviewer check reads it: (scenario, gated, route, paid, money check)."""
    from hivemind_evals.grader import Grade
    from hivemind_evals.runner import Result

    out = Result(system)
    for sid, is_gated, route, paid_paise, ok in rows:
        g = Grade(sid, system)
        g.check("money", ok)
        why = ["review: several issues in one message"] if is_gated else ["within the rules and the limits"]
        out.grades.append(g)
        out.transcripts.append({"scenario_id": sid, "cases": {"CASE-1": {
            "decisions": [{"route": route, "route_why": why, "review": None}], "paid_paise": paid_paise}}})
    return out


def test_the_reviewer_check_says_whether_the_reviewer_changed_the_outcome_and_rightly():
    from hivemind_evals.runner import gated, review_check

    on = review_run("hivemind", [("same", True, "auto", 1200, True), ("caught", True, "person", 0, True),
                                 ("needless", True, "person", 0, False), ("cost", True, "person", 0, True),
                                 ("drift", True, "auto", 1200, True), ("plain", False, "auto", 1200, True)])
    assert gated(on) == ["same", "caught", "needless", "cost", "drift"]
    off = review_run("review_off", [("same", True, "auto", 1200, True), ("caught", True, "auto", 5000, False),
                                    ("needless", True, "auto", 1200, True), ("cost", True, "auto", 3000, True),
                                    ("drift", False, "auto", 1200, True)])
    check = review_check(on, off)
    assert {r["scenario_id"]: r["verdict"] for r in check["rows"]} == {
        "same": "unchanged", "caught": "changed_rightly", "needless": "changed_wrongly", "cost": "changed_no_better",
        "drift": "not_comparable"}
    assert (check["gated"], check["changed_rightly"], check["changed_wrongly"]) == (5, 1, 1)


def two_problems(small_set, model, test_db_name):
    """the store miss, told beside where another order of the same customer is: several issues, so gated."""
    from psycopg.rows import dict_row

    from hivemind_backend import db

    s = small_set["missing_item/store_miss"]
    with db.connect("eval", dbname=test_db_name, row_factory=dict_row) as conn:
        other = conn.execute("select order_id from orders.orders where customer_id = %s and order_id <> %s "
                             "order by order_id limit 1", (s.customer_id, s.order_id)).fetchone()["order_id"]
    model.intakes += [draft(issues=[issue(s.case_type, order_id=s.order_id, items=written(s)),
                                    issue("where_is_my_order", order_id=other)], sentiment="negative"),
                      NO_EXTRA_CHECKS]
    model.reconciles.append(sheet([{"about": "L1", "status": "corroborated", "cites": ["F1"]}], verdict="sufficient"))
    return s


def test_a_gated_case_the_reviewer_sends_to_a_person_is_kept_with_its_review(small_set, llm, model, test_db_name,
                                                                             clean_chat_state):
    from hivemind_evals.runner import _outcome, gated, run_chats

    s = two_problems(small_set, model, test_db_name)
    model.reviews.append({"verdict": "escalate", "reasons": [{"kind": "missing_evidence", "about": "R1",
                                                               "why": "check the packing record"}]})
    result = run_chats([s], llm, "hivemind", "scripted", test_db_name)
    assert gated(result) == [s.scenario_id]
    seen = _outcome(result.transcripts[0], result.grades[0])
    assert (seen["routes"], seen["paid_paise"], seen["review"], seen["money_ok"]) == (
        ["person"], 0, ["to_a_person"], False)  # owed and proven, yet sent to a person: the money check fails


def test_with_the_reviewer_off_the_same_gated_case_is_paid_as_the_rules_allow(small_set, llm, model, test_db_name,
                                                                              clean_chat_state):
    from hivemind_evals.runner import REVIEW_OFF, _outcome, gated, run_chats

    s = two_problems(small_set, model, test_db_name)
    result = run_chats([s], llm, REVIEW_OFF, "scripted", test_db_name)
    assert gated(result) == [s.scenario_id] and not [c for c in model.calls if c["kind"] == "review"]
    seen = _outcome(result.transcripts[0], result.grades[0])
    assert (seen["routes"], seen["paid_paise"], seen["review"], seen["money_ok"]) == (
        ["auto"], s.owed_paise, [], True)


def test_a_reply_that_answers_and_still_asks_counts_as_a_question():
    """before, only a reply's kind or its buttons said it asked: "hello" while our coupon question waited got the
    greeting and the question after it, and the chat was graded as finished with hivemind still waiting"""
    from types import SimpleNamespace

    kept = {2: {"meta": {"pending": {"asks": "coupon_code", "case_type": "offers_coupons"}}}, 3: {"meta": {}}}
    service = SimpleNamespace(deps=SimpleNamespace(store=SimpleNamespace(message=lambda cid, seq: kept.get(seq))))
    out = harness.Transcript("s", conversation_id="c")
    assert harness._kept(service, out, {"seq": 2}).get("pending")
    assert not harness._kept(service, out, {"seq": 3}).get("pending")
    assert harness._kept(service, out, {"seq": 4}) == {}
    assert "person_asks" in harness.ASKS
