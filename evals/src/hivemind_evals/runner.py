"""runs the small set (record 014) and the b.6 comparison, and sums them up.

- small set: each scenario once, a fresh chat each, on hivemind as built; the customer is simulated (models.toml) or
  scripted.
- b.6 (blueprint part b.6, record 003's reopen test): the same scenarios with the same fixed first message, on three
  systems: hivemind (the case lead plans), "minimum plan only" (the case lead switched off), and the single-agent
  baseline. the evaluation database is rebuilt before each system, so none sees another's cases.
- the reviewer check (blueprint b.6, build phase 4.4): the scenarios whose case the router gated for review, run
  again on a rebuilt database with the reviewer switched off; how often the reviewer changed the outcome, and
  whether rightly by the grader's money check against the truth.
"""

import time
from collections import Counter
from dataclasses import dataclass, field

from hivemind_agents.llm import ModelRouter
from hivemind_backend import db
from hivemind_evals import baseline, harness, scenarios
from hivemind_evals.customer import ScriptedCustomer, SimulatedCustomer
from hivemind_evals.grader import Grade, conclusion_right, grade_scenario, read_records
from hivemind_evals.scenarios import Scenario

SYSTEMS = ("hivemind", "minimum", "baseline")
REVIEW_OFF = "review_off"  # hivemind with the reviewer switched off


@dataclass
class Result:
    system: str
    grades: list[Grade] = field(default_factory=list)
    transcripts: list[dict] = field(default_factory=list)

    def summary(self) -> dict:
        checks: Counter = Counter()
        failed: Counter = Counter()
        run = [g for g in self.grades if g.not_run is None]
        for g in run:
            for name, c in g.checks.items():
                if c["ok"] is not None:
                    checks[name] += 1
                    failed[name] += c["ok"] is False
        total = lambda key: sum(g.metrics.get(key, 0) or 0 for g in run)
        return {"system": self.system, "scenarios": len(run), "not_run": [g.scenario_id for g in self.grades
                                                                          if g.not_run is not None],
                "passed": sum(g.passed for g in self.grades),
                "checks": {name: f"{checks[name] - failed[name]}/{checks[name]}" for name in sorted(checks)},
                "false_corroborations": sum(g.metrics.get("false_corroboration", 0) for g in run),
                "wrong_orders": total("wrong_orders"), "questions": total("questions"),
                "model_calls": total("model_calls"), "tokens": total("tokens"),
                "seconds": round(total("seconds"), 1)}


def load_scenarios(dbname: str, only: list[tuple[str, str]] | None = None, hard: bool = False,
                   photos: bool = False) -> list[Scenario]:
    from psycopg.rows import dict_row

    with db.connect("eval", dbname=dbname, row_factory=dict_row) as conn:
        if hard:
            return scenarios.load_hard(conn)
        return scenarios.load(conn, only or (scenarios.PHOTOS if photos else None))


def _false_corroboration(s: Scenario, claims: list[dict]) -> int:
    """an item the truth says came (or came undamaged), called corroborated: the mistake that would pay a false
    claim."""
    if s.case_type not in ("item_missing_or_wrong", "quality") or s.owed_paise > 0:
        return 0
    skus = {i["sku"] for i in s.items}
    return sum(1 for c in claims if c.get("sku") in skus and c["status"] == "corroborated")


def _kept(records) -> dict:
    """what the report keeps of each case, so a miss can be read after the database is rebuilt: the plan's notes,
    each finding's type and facts (a note's label, never its words), the last fact sheet."""
    if records is None:
        return {}
    return {case_id: {"plan_source": (records.plans.get(case_id) or {}).get("plan", {}).get("source"),
                      "plan_replans": (records.plans.get(case_id) or {}).get("plan", {}).get("replans"),
                      "plan_checks": [t["capability"] for t in
                                      (records.plans.get(case_id) or {}).get("plan", {}).get("tasks", [])],
                      "plan_note": (records.plans.get(case_id) or {}).get("plan", {}).get("note"),
                      "findings": [{"type": f["type"], "facts": f["facts"]} for f in records.findings.get(case_id, [])],
                      "sheet": (records.sheets.get(case_id) or [None])[-1],
                      "decisions": [{"route": d["record"].get("route"), "route_why": d["record"].get("route_why", []),
                                     "review": (d["record"].get("review") or {}).get("outcome")}
                                    for d in records.decisions.get(case_id, [])],
                      "paid_paise": sum(r["amount_paise"] for r in records.refunds.get(case_id, []))}
            for case_id in records.findings}


def run_chats(chosen: list[Scenario], llm: ModelRouter, system: str, customer: str, dbname: str,
              customer_llm: ModelRouter | None = None, pause_s: float = 0.0) -> Result:
    shop = harness.business(dbname)
    service = harness.make_service(shop, llm, case_lead=system != "minimum", reviewer=system != REVIEW_OFF)
    try:
        return _run(chosen, llm, system, customer, dbname, customer_llm, pause_s, shop, service)
    finally:
        harness.close_service(service)


def _run(chosen, llm, system, customer, dbname, customer_llm, pause_s, shop, service) -> Result:
    from psycopg.rows import dict_row

    out = Result(system)
    for n, s in enumerate(chosen):
        if n and pause_s:
            time.sleep(pause_s)  # a free per-minute limit (flash-lite: 15 requests a minute)
        who = ScriptedCustomer(s) if customer == "scripted" else SimulatedCustomer(s, customer_llm or llm)
        t = harness.run_chat(s, who, service, shop)
        with db.connect("eval", dbname=dbname, row_factory=dict_row) as conn:
            records = read_records(conn, t.conversation_id) if t.conversation_id else None
        g = grade_scenario(s, t, records, system) if records else Grade(s.scenario_id, system)
        if records is None:
            g.check("finished", False, t.error or "no chat")
        sheet_claims = [c for case_sheets in (records.sheets.values() if records else []) for sheet in
                        case_sheets[-1:] for c in sheet["claims"]]
        g.metrics["false_corroboration"] = sum(_false_corroboration(p, sheet_claims) for p in s.parts())
        out.grades.append(g)
        out.transcripts.append({"scenario_id": s.scenario_id, "conversation_id": t.conversation_id,
                                "turns": t.turns, "error": t.error, "cases": _kept(records)})
    return out


def run_baseline(chosen: list[Scenario], llm: ModelRouter, dbname: str, pause_s: float = 0.0) -> Result:
    shop = harness.business(dbname)
    out = Result("baseline")
    for n, s in enumerate(chosen):
        if n and pause_s:
            time.sleep(pause_s)
        r = baseline.run(s, shop, llm)
        g = Grade(s.scenario_id, "baseline", metrics={"model_calls": r.model_calls, "tokens": r.tokens,
                                                      "seconds": r.seconds, "verdict": r.verdict,
                                                      "reads": len(r.steps), "early_finals": r.early_finals})
        ok, detail = conclusion_right(s, r.claims, r.verdict)
        g.check("conclusion", ok, detail)
        g.check("evidence", r.uncited == 0, f"{r.uncited} status(es) cite no read")
        g.check("finished", r.error is None, r.error or "")
        g.metrics["false_corroboration"] = _false_corroboration(s, r.claims)
        out.grades.append(g)
        out.transcripts.append({"scenario_id": s.scenario_id, "steps": r.steps, "claims": r.claims,
                                "error": r.error})
    return out


def b6_scenarios(chosen: list[Scenario]) -> list[Scenario]:
    """the comparison covers what the case lead plans: the case types with a minimum plan (not coupons)."""
    return [s for s in chosen if s.case_type in ("item_missing_or_wrong", "payment_failed")]


# the reviewer check (phase 4.4)

REVIEW_VERDICTS = ("unchanged", "changed_rightly", "changed_wrongly", "changed_no_better", "not_comparable")


def _gated(transcript: dict) -> bool:
    return any(why.startswith("review:") for case in transcript.get("cases", {}).values()
               for d in case.get("decisions", []) for why in d["route_why"])


def gated(result: Result) -> list[str]:
    """the scenarios with a case the router gated for review."""
    return [t["scenario_id"] for t in result.transcripts if _gated(t)]


def _outcome(t: dict, g: Grade) -> dict:
    cases = t.get("cases", {}).values()
    money = [c["ok"] for name, c in g.checks.items() if name in ("money", "also_money") and c["ok"] is not None]
    return {"routes": [d["route"] for c in cases for d in c.get("decisions", [])],
            "paid_paise": sum(c.get("paid_paise", 0) for c in cases),
            "money_ok": all(money) if money else None,
            "review": [d["review"] for c in cases for d in c.get("decisions", []) if d.get("review")],
            "gated": _gated(t)}


def review_check(on: Result, off: Result) -> dict:
    """each scenario of the run without the reviewer against the same one with it: unchanged (the same routes and
    the same money), changed rightly (only the run with the reviewer passes the money check), changed wrongly (only
    the one without), changed no better (both pass: a person's time spent, or both fail), not comparable (gated in
    one run only: the models read the case differently)."""
    with_reviewer = {g.scenario_id: (g, t) for g, t in zip(on.grades, on.transcripts)}
    rows, counts = [], Counter()
    for g_off, t_off in zip(off.grades, off.transcripts):
        g_on, t_on = with_reviewer[g_off.scenario_id]
        a, b = _outcome(t_on, g_on), _outcome(t_off, g_off)
        if not (a["gated"] and b["gated"]):
            verdict = "not_comparable"
        elif (a["routes"], a["paid_paise"]) == (b["routes"], b["paid_paise"]):
            verdict = "unchanged"
        elif a["money_ok"] and not b["money_ok"]:
            verdict = "changed_rightly"
        elif b["money_ok"] and not a["money_ok"]:
            verdict = "changed_wrongly"
        else:
            verdict = "changed_no_better"
        counts[verdict] += 1
        rows.append({"scenario_id": g_off.scenario_id, "verdict": verdict, "with_reviewer": a, "without": b})
    return {"gated": len(rows), **{v: counts[v] for v in REVIEW_VERDICTS}, "rows": rows}
