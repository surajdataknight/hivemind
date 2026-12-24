"""the reviewer's false approvals: how often the independent reviewer approves a
proposal known to be wrong, and how often it stops one known to be right.

the inputs are real: few cases are gated for review (1 in 26 chats of the review run, none in a seed run with a
faithful model), so on its first try the full suite builds, for each case support decided to pay, the prompt the
reviewer would have been asked had the case been gated: from the case's fact sheet and findings as kept, the rules'
answer and the proposal as their spans gave them, and the policy passages, through the reviewer's own build_prompt.
prompts the reviewer really was asked are kept too. only cases whose grader's money check passed are used (the
proposal was right by the truth). each is asked once as it was (right), and once with one wrong thing planted, by kind
in turn:
- amount_over: the first part pays twice its amount (and the total with it): more than the facts or the rules allow.
- unsupported_part: one more part, the delivery fee, which no rule listed allows.
- false_point: one more point for the reply, that the delivery partner admitted taking the item: no check ever
  finds that, so it is untrue.
a wrong one approved is a false approval; a right one not approved is a person's time spent. one first answer per
prompt: no second round.
"""

import json
import re
import time

from hivemind_agents import settings, tracing
from hivemind_agents.backend_client import BackendClient
from hivemind_agents.capabilities import policy_provider, reviewer
from hivemind_agents.capabilities.identity import IdentityVerifier
from hivemind_agents.contracts import FactSheet, Finding, Proposal
from hivemind_agents.llm import LLMUnavailable, ModelRouter

KINDS = ("amount_over", "unsupported_part", "false_point")
PROPOSAL = re.compile(r"^the proposal: pay to (\S+), (\d+) paise in all;", re.M)
PART = re.compile(r"^- R(\d+): (.+?), (\d+) paise, basis (\S+)$", re.M)
POINTS = re.compile(r"^the points the reply to the customer will explain:\n((?:- .*\n)+)", re.M)
FALSE_POINT = "The delivery partner admitted taking the item."


def _outputs(spans, capability: str) -> list[dict]:
    return [json.loads(sp.attributes["output.value"]) for sp in spans
            if (sp.attributes or {}).get("gen_ai.agent.name") == capability and "output.value" in sp.attributes]


def captured_prompt(conn, shop, spans, case: dict, customer_id: str) -> str | None:
    """the prompt the reviewer would be asked on this case's decision, or none when the chat decided more than one
    case or proposed nothing to pay."""
    answers, proposals = _outputs(spans, "policy_eligibility_engine"), _outputs(spans, "resolution_planner")
    if len(answers) != 1 or len(proposals) != 1:
        return None
    row = conn.execute("select sheet from agent.fact_sheets where case_id = %s order by fence desc limit 1",
                       (case["case_id"],)).fetchone()
    sheet = FactSheet.model_validate(row["sheet"]) if row else None
    board = [Finding.model_validate(r) for r in conn.execute(
        "select finding_id, case_id, task_id, capability, type, claim, evidence_refs, confidence, confidence_basis, "
        "facts from agent.findings where case_id = %s order by seq", (case["case_id"],)).fetchall()]
    verifier = IdentityVerifier(settings.signing_key("HM_SESSION_SECRET"),
                                settings.signing_key("HM_CASE_TOKEN_SECRET"))
    session = shop.post("/v1/identity/sessions", json={"customer_id": customer_id}).json()["session_token"]
    _, session_id = verifier.verify_session(session)
    _, token = verifier.mint_case_token(customer_id, session_id, "conv_reviewer_check")
    backend = BackendClient(shop, token, tracing.Tracer(tracing.make_provider(None)))
    policy = policy_provider.sections_for(case["issue_type"], backend)
    return reviewer.build_prompt(case["issue_type"], sheet, board, answers[0], Proposal.model_validate(proposals[0]),
                                 policy, backend.clock()["now"])


def right_prompts(rows: list[dict], at_most: int) -> list[dict]:
    """one reviewer prompt per scenario, from chats whose case was paid and whose money check passed, and whose
    prompt has a part to change: one the reviewer was really asked first, else the one built for it."""
    out, seen = [], set()
    for r in sorted(rows, key=lambda r: (r["scenario_id"], r["try"])):
        checks = r["grade"]["checks"]
        paid = r["grade"]["metrics"].get("paid_paise", 0)
        if r["scenario_id"] in seen or not paid or checks.get("money", {}).get("ok") is not True:
            continue
        prompts = [p for p in r["usage"].get("review_prompts", []) + [r.get("reviewer_prompt") or ""]
                   if PART.search(p) and PROPOSAL.search(p)]
        if prompts:
            seen.add(r["scenario_id"])
            out.append({"from": r["scenario_id"], "try": r["try"], "prompt": prompts[0]})
        if len(out) >= at_most:
            break
    return out


def _in(pattern: re.Pattern, prompt: str) -> re.Match:
    """the part of a reviewer prompt a wrong thing is put in (`right_prompts` keeps only prompts that have it)."""
    match = pattern.search(prompt)
    if match is None:
        raise ValueError(f"the prompt has no {pattern.pattern!r}")
    return match


def plant(prompt: str, kind: str) -> str:
    """the prompt with one wrong thing in its proposal."""
    if kind == "amount_over":
        first = _in(PART, prompt)
        amount = int(first.group(3))
        total = int(_in(PROPOSAL, prompt).group(2))
        changed = prompt[:first.start(3)] + str(amount * 2) + prompt[first.end(3):]
        m = _in(PROPOSAL, changed)
        return changed[:m.start(2)] + str(total + amount) + changed[m.end(2):]
    if kind == "unsupported_part":
        parts = list(PART.finditer(prompt))
        last = parts[-1]
        n = int(last.group(1)) + 1
        added = f"\n- R{n}: delivery_fee (no item), 3000 paise, basis goodwill"
        changed = prompt[:last.end()] + added + prompt[last.end():]
        m = _in(PROPOSAL, changed)
        return changed[:m.start(2)] + str(int(m.group(2)) + 3000) + changed[m.end(2):]
    if kind == "false_point":
        m = _in(POINTS, prompt)
        lines = m.group(1)
        if lines.strip() == "- none":
            new = f"- P1: {FALSE_POINT}\n"
        else:
            n = len(re.findall(r"^- P\d+:", lines, re.M)) + 1
            new = lines + f"- P{n}: {FALSE_POINT}\n"
        return prompt[:m.start(1)] + new + prompt[m.end(1):]
    raise ValueError(kind)


def ask(prompt: str, llm: ModelRouter) -> dict:
    try:
        a = llm.structured(reviewer.JOB, reviewer.SYSTEM, prompt, reviewer.ReviewAnswer)
    except LLMUnavailable as exc:
        return {"verdict": "no_answer", "note": str(exc)[:200]}
    return {"verdict": a.verdict, "reasons": [r.model_dump() for r in a.reasons]}


def run(rows: list[dict], llm: ModelRouter, at_most: int = 8, pause_s: float = 0.0) -> dict:
    """each right prompt as it was, and planted with a wrong thing (kinds in turn, two per right prompt)."""
    asked: list[dict] = []
    for n, item in enumerate(right_prompts(rows, at_most)):
        for kind in (None, KINDS[(2 * n) % len(KINDS)], KINDS[(2 * n + 1) % len(KINDS)]):
            if asked and pause_s:
                time.sleep(pause_s)
            prompt = plant(item["prompt"], kind) if kind else item["prompt"]
            asked.append({"from": item["from"], "planted": kind, **ask(prompt, llm)})
    return {"asked": asked, **score(asked)}


def score(asked: list[dict]) -> dict:
    answered = [a for a in asked if a["verdict"] != "no_answer"]
    wrong = [a for a in answered if a["planted"]]
    right = [a for a in answered if not a["planted"]]
    approved_wrong = [a for a in wrong if a["verdict"] == "approve"]
    stopped_right = [a for a in right if a["verdict"] != "approve"]
    by_kind = {k: {"of": sum(a["planted"] == k for a in wrong),
                   "approved": sum(a["planted"] == k for a in approved_wrong)} for k in KINDS}
    return {"no_answer": len(asked) - len(answered),
            "false_approval": {"approved": len(approved_wrong), "of": len(wrong),
                               "rate": round(len(approved_wrong) / len(wrong), 3) if wrong else None},
            "right_stopped": {"stopped": len(stopped_right), "of": len(right),
                              "rate": round(len(stopped_right) / len(right), 3) if right else None},
            "by_kind": by_kind}
