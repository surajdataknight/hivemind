"""the independent reviewer without the database: what it is shown and the fences around its answer.
the model is scripted, so these tests check what hivemind does with an answer, not how well a model reviews."""

import json

import pytest

from hivemind_agents import settings, tracing
from hivemind_agents.capabilities import reviewer
from hivemind_agents.contracts import Decision, FactSheet, Finding, PolicySection, Proposal, ProposedPart
from hivemind_agents.llm import ModelRouter
from scripted import ScriptedModel

CASE = "CASE-00000000TEST"
POLICY = [PolicySection(policy_id="refund_policy", version="abcd1234", title="Refunds", text="A refund goes back.",
                        evidence_ref="ev_policy")]


def router(model) -> ModelRouter:
    return ModelRouter(settings.load_models(), tracing.Tracer(tracing.make_provider(None)),
                       {"google": lambda: model, "groq": lambda: model}, busy_waits=(), sleep=lambda s: None)


def board() -> list[Finding]:
    return BOARD


BOARD = [Finding(case_id=CASE, task_id="m1", capability="inventory_store", type="store.item_not_scanned",
                 claim="Butter was not scanned at packing.", evidence_refs=["ev_scan"], confidence="high",
                 facts={"sku": "SKU-0001"}),
         Finding(case_id=CASE, task_id="m2", capability="risk", type="risk.assessment",
                 claim="Risk band elevated (score 0.35) from 1 signal(s); handling proceed_with_cap.",
                 evidence_refs=["ev_risk"], confidence="medium", facts={"band": "elevated"})]


def decision(points=("Butter: the records show it was not delivered.", "Paid back in full.")) -> Decision:
    proposal = Proposal(kind="refund", destination="refund_to_source", total_paise=6200,
                        parts=[ProposedPart(part="line:1", name="Butter", amount_paise=6200, basis="proven")],
                        rationale_summary="the customer did not say where; the original payment method",
                        explanation_points=list(points), source="default")
    eligibility = {"rules_version": "rules@test", "risk_band": "elevated",
                   "profile": {"earlier_claims": 1, "claim_ratio": 0.1},
                   "parts": [{"part": "line:1", "name": "Butter", "outcome": "remedy", "max_amount_paise": 6200,
                              "basis": "proven", "allowed": ["refund_to_source", "wallet_credit"],
                              "rule": "item.corroborated", "why": "records_show_it_missing"}]}
    return Decision(route="review", why=["review: risk band elevated"], eligibility=eligibility, proposal=proposal)


def sheet() -> FactSheet:
    b = board()
    return FactSheet(case_id=CASE, round=1, verdict="sufficient", source="reconciler",
                     facts=[{"statement": "Butter was not packed.", "finding_ids": [b[0].finding_id]}],
                     claims=[{"about": "Butter", "sku": "SKU-0001", "status": "corroborated",
                              "finding_ids": [b[0].finding_id]}])


def review(*answers, points=None):
    model = ScriptedModel()
    model.reviews.extend(answers)
    d = decision() if points is None else decision(points)
    result, proposal = reviewer.review("item_missing_or_wrong", sheet(), board(), d, POLICY, router(model),
                                       d.why)
    return result, proposal, [c for c in model.calls if c["kind"] == "review"]


def reason(kind, about, why="x"):
    return {"kind": kind, "about": about, "why": why}


def test_an_approve_lets_support_act_alone_as_proposed():
    result, proposal, calls = review({"verdict": "approve", "reasons": []})
    assert (result.outcome, len(calls), result.gate) == ("approved", 1, ["review: risk band elevated"])
    assert proposal == decision().proposal


@pytest.mark.parametrize("answer", [
    {"verdict": "escalate", "reasons": [reason("missing_evidence", "R1")]},
    {"verdict": "revise", "reasons": [reason("amount_exceeds_fact", "R1")]},                  # pay less: a person
    {"verdict": "revise", "reasons": [reason("false_explanation", "P1"), reason("policy_mismatch", "R1")]},
    {"verdict": "revise", "reasons": [reason("false_explanation", "P9")]},                    # no such point
    {"verdict": "revise", "reasons": []},                                                     # nothing to change
])
def test_anything_but_striking_an_untrue_point_sends_the_case_to_a_person(answer):
    result, proposal, calls = review(answer)
    assert (result.outcome, len(calls)) == ("to_a_person", 1)
    assert proposal == decision().proposal  # the reviewer never changes an amount itself


def test_a_revise_strikes_the_untrue_point_and_the_reviewer_looks_once_more():
    result, proposal, calls = review({"verdict": "revise", "reasons": [reason("false_explanation", "p2")]},
                                     {"verdict": "approve", "reasons": []})
    assert (result.outcome, len(calls)) == ("revised_then_approved", 2)
    assert proposal.explanation_points == ["Butter: the records show it was not delivered."]
    assert result.struck_points == ["Paid back in full."]
    assert "P2" not in calls[1]["prompt"] and proposal.total_paise == 6200


def test_a_second_revise_goes_to_a_person():
    strike = {"verdict": "revise", "reasons": [reason("false_explanation", "P1")]}
    result, _, calls = review(strike, strike)
    assert (result.outcome, len(calls), result.why) == ("to_a_person", 2, "the reviewer asked for a second revise")


def test_no_answer_goes_to_a_person():
    result, _, _ = review(RuntimeError("400 bad request"))
    assert (result.outcome, result.rounds[0].verdict) == ("to_a_person", "no_answer")


def test_the_reviewer_sees_the_facts_rules_proposal_and_policy_but_never_the_chat():
    _, _, calls = review({"verdict": "approve", "reasons": []})
    prompt = calls[0]["prompt"]
    for seen in ("F1 [inventory_store] Butter was not scanned at packing.", "Butter: corroborated (from F1)",
                 "line:1 (Butter): remedy, up to 6200 paise, basis proven", "R1: line:1 (Butter), 6200 paise",
                 "P1: Butter: the records show it was not delivered.", "[refund_policy@abcd1234] Refunds",
                 "risk band: elevated; earlier claims in 180 days: 1"):
        assert seen in prompt, seen
    assert calls[0]["system"] == reviewer.SYSTEM


def test_the_review_goes_to_its_own_job_and_model():
    job = settings.load_models().job(reviewer.JOB)
    assert (job.provider, job.model, job.fallback_provider, job.fallback) == (
        "groq", "openai/gpt-oss-120b", "google", "gemma-4-31b-it")


def test_the_answer_shape_fits_groqs_strict_mode():
    from hivemind_agents.llm import strict_schema
    shape = strict_schema(reviewer.ReviewAnswer)
    assert shape["required"] == ["verdict", "reasons"] and shape["additionalProperties"] is False
    json.dumps(shape)


def test_the_prompt_states_the_limits_the_answer_is_checked_against():
    import inspect

    reasons = next(m.max_length for m in reviewer.ReviewAnswer.model_fields["reasons"].metadata
                   if hasattr(m, "max_length"))
    why = next(m.max_length for m in reviewer.ReviewReason.model_fields["why"].metadata if hasattr(m, "max_length"))
    assert f"in one sentence under {why} characters; at most {reasons} reasons" in inspect.getsource(
        reviewer.build_prompt)


def test_a_six_line_order_reaches_the_reviewer_whole():
    lines = [{"line_no": i, "name": f"Green Valley Long Product Name Number {i} (500 g)", "qty": 2,
              "sku": f"SKU-LNG-00{i}", "status": "ORDERED", "unit_paise": 12000} for i in range(1, 7)]
    order = Finding(case_id=CASE, task_id="m3", capability="order", type="order.status",
                    claim="The order was delivered.", evidence_refs=["ev_order"], confidence="high",
                    facts={"order_id": "ORD-100217", "status": "DELIVERED", "lines": lines, "total_paise": 144000,
                           "placed_at": "2026-10-04T13:50:08Z", "delivered_at": "2026-10-04T14:00:46Z"})
    prompt = reviewer.build_prompt("item_missing_or_wrong", sheet(), BOARD + [order], decision().eligibility,
                                   decision().proposal, POLICY)
    assert json.dumps(order.facts, ensure_ascii=False, sort_keys=True) in prompt


def test_the_reviewer_is_told_the_cases_time_in_every_round():
    model = ScriptedModel()
    model.reviews.extend([{"verdict": "revise", "reasons": [reason("false_explanation", "P2")]},
                          {"verdict": "approve", "reasons": []}])
    d = decision()
    reviewer.review("item_missing_or_wrong", sheet(), board(), d, POLICY, router(model), d.why,
                    now="2026-10-05T14:30:00Z")
    prompts = [c["prompt"] for c in model.calls if c["kind"] == "review"]
    assert len(prompts) == 2
    assert all("the time now: 2026-10-05T14:30:00Z (8:00 PM on 5 October 2026 in india)." in p for p in prompts)
