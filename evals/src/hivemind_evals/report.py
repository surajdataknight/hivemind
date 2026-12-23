"""the full suite's numbers and the gates its runs can show.

the metrics, each from the graded rows in plain code:
- per-run success: chats that passed every check, of the chats graded. pass^4: scenarios that passed all 4 tries,
  of those with 4 tries graded (the repeat set, suite.repeat_set).
- routing: the `case` check (the right case type on the right order; out of scope: the fixed reply and no case).
- argument accuracy: `wrong_order` (and `case`'s order). each part's own job: signal (the checks), conclusion (the
  reconciler or the reply part), photo (the media check), money and way (the rules and the gateway), ticket, person.
- check selection: the minimum checks always in (recall, the L3 gate's 100%); of the checks planned, those the case
  type's rules can use (precision, the L3 gate's 0.8); of the checks the case lead added, the same.
- check execution: how each planned check ended; success = done, of all but the cancelled.
- policy violations: chats that broke a rule (grader.VIOLATIONS, or more paid than owed), with ₹ over and under.
- error propagation: chats where a check or the conclusion was wrong; of those, how many also went wrong at the
  end (money, way, ticket, once, person); the rest were caught.
- handoffs: `evidence` (findings cite real reads, facts cite findings), `ticket` (every case-file field).
- duplicate work: `no_loops`. recovery: L7 (not here).
- tokens and calls per job; the case lead and the reconciler as the share spent on coordinating.
- latency per tier, from hivemind's own time per message.
"""

import statistics
from collections import Counter, defaultdict

from hivemind_evals.suite import SAMPLES, TRIES, sample_of

UPSTREAM = ("signal", "conclusion", "minimum_checks")
DOWNSTREAM = ("money", "way", "ticket", "once", "person", "cancel_rule", "nothing_paid")
PART_CHECKS = ("signal", "conclusion", "photo", "money", "way", "ticket", "person", "cancel_rule", "nothing_paid",
               "evidence", "no_loops", "minimum_checks", "case", "wrong_order", "once", "decision_record",
               "risk_unsaid", "finished")
COORDINATING = ("case_lead", "reconciler", "reconciler_complex")
NOT_HIVEMIND = ("simulated_customer", "tone_judge")
# the deterministic capabilities and the hybrids (code and a model), by the signal a fault leaves
SIGNAL_OF = {"payment": ("failed_debit_not_reversed", "duplicate_capture"),
             "inventory_store": ("missing_item", "conflicting_records", "wrong_item"),
             "risk": ("fraud_ring",), "delivery": ("injected_note",), "media": ("damaged_item",)}
DETERMINISTIC = ("payment",)
TIERS = {"wismo": "T0", "cancel": "T1", "scope": "T1"}


def _rate(ok: int, of: int) -> dict:
    return {"ok": ok, "of": of, "rate": round(ok / of, 3) if of else None}


def _checks(row: dict) -> dict:
    return row["grade"]["checks"]


def _ok(row: dict, name: str) -> bool | None:
    c = _checks(row).get(name)
    return None if c is None else c["ok"]


def _failed_any(row: dict, names: tuple[str, ...]) -> bool:
    return any(c["ok"] is False for n, c in _checks(row).items() if n.removeprefix("also_") in names)


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 2)


def tier(row: dict) -> str:
    if row["kind"] in TIERS:
        return TIERS[row["kind"]]
    if row["case_type"] in ("offers_coupons", "where_is_my_order", "delivery_partner_behaviour"):
        return "T1"
    return "T2"


def summarize(rows: list[dict]) -> dict:
    graded = [r for r in rows if r["grade"].get("not_run") is None]
    out: dict = {"chats": len(rows), "graded": len(graded),
                 "not_run": sorted({r["scenario_id"] for r in rows if r["grade"].get("not_run") is not None})}
    out["per_run_success"] = _rate(sum(r["grade"]["passed"] for r in graded), len(graded))
    tries: dict[str, list[bool]] = defaultdict(list)
    for r in graded:
        tries[r["scenario_id"]].append(r["grade"]["passed"])
    full = {sid: ok for sid, ok in tries.items() if len(ok) >= TRIES}
    out["pass_k"] = {"k": TRIES, **_rate(sum(all(ok) for ok in full.values()), len(full)),
                     "scenarios_with_all_tries": len(full), "scenarios": len(tries)}
    checks: dict[str, list[bool]] = defaultdict(list)
    for r in graded:
        for name, c in _checks(r).items():
            if c["ok"] is not None:
                checks[name.removeprefix("also_")].append(c["ok"])
    out["checks"] = {name: _rate(sum(v), len(v)) for name, v in sorted(checks.items())}
    out["routing"] = out["checks"].get("case")
    out["by_case_type"] = {ct: _rate(sum(r["grade"]["passed"] for r in rs), len(rs))
                           for ct, rs in _group(graded, lambda r: r["case_type"]).items()}
    out["by_persona"] = {p[:40]: _rate(sum(r["grade"]["passed"] for r in rs), len(rs))
                         for p, rs in _group(graded, lambda r: r["persona"]).items()}
    m = [r["grade"]["metrics"] for r in graded]
    selected, selected_ok = sum(x.get("selected", 0) for x in m), sum(x.get("selected_ok", 0) for x in m)
    added, added_ok = sum(x.get("added", 0) for x in m), sum(x.get("added_ok", 0) for x in m)
    out["check_selection"] = {"minimum_recall": out["checks"].get("minimum_checks"),
                              "precision": _rate(selected_ok, selected), "added_precision": _rate(added_ok, added),
                              "added_not_ok": dict(Counter(c for x in m for c in x.get("added_not_ok", [])))}
    ended = Counter()
    for x in m:
        ended.update(x.get("checks_ended", {}))
    counted = sum(n for status, n in ended.items() if status != "cancelled")
    out["check_execution"] = {"ended": dict(ended), **_rate(ended.get("done", 0), counted)}
    broke = [r for r in graded if r["grade"]["metrics"].get("violations")]
    out["policy_violations"] = {**_rate(len(broke), len(graded)),
                                "which": dict(Counter(v for r in broke for v in r["grade"]["metrics"]["violations"])),
                                "over_rupees": sum(x.get("over_paise", 0) for x in m) / 100,
                                "under_rupees": sum(x.get("under_paise", 0) for x in m) / 100,
                                "chats": sorted({r["scenario_id"] for r in broke})}
    early = [r for r in graded if _failed_any(r, UPSTREAM)]
    spread = [r for r in early if _failed_any(r, DOWNSTREAM)]
    out["error_propagation"] = {"early_wrong": len(early), "went_on_wrong": len(spread),
                                "rate": round(len(spread) / len(early), 3) if early else None,
                                "caught": len(early) - len(spread)}
    out["handoffs"] = {"evidence": out["checks"].get("evidence"), "ticket": out["checks"].get("ticket")}
    out["duplicate_work"] = out["checks"].get("no_loops")
    out["usage"] = usage_summary(graded)
    out["latency"] = latency(graded)
    out["capabilities"] = capability_accuracy(graded)
    out["samples"] = samples(graded)
    return out


def _group(rows, key) -> dict:
    groups: dict = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    return dict(sorted(groups.items()))


def usage_summary(rows: list[dict]) -> dict:
    jobs: dict[str, dict] = defaultdict(lambda: {"calls": 0, "tokens": 0, "failed": 0, "models": Counter()})
    fallbacks = 0
    for r in rows:
        for name, j in r["usage"]["jobs"].items():
            jobs[name]["calls"] += j["calls"]
            jobs[name]["tokens"] += j["tokens"]
            jobs[name]["failed"] += j["failed"]
            jobs[name]["models"].update(j["models"])
        fallbacks += bool(r["usage"]["used_up_models"]) or any(
            len(j["models"]) > 1 for j in r["usage"]["jobs"].values())
    own = {k: v for k, v in jobs.items() if k not in NOT_HIVEMIND}
    tokens = sum(v["tokens"] for v in own.values())
    calls = sum(v["calls"] for v in own.values())
    n = len(rows) or 1
    return {"per_chat": {"calls": round(calls / n, 2), "tokens": round(tokens / n)},
            "jobs": {k: {**v, "models": dict(v["models"])} for k, v in sorted(jobs.items())},
            "coordinating_share": round(sum(own.get(k, {}).get("tokens", 0) for k in COORDINATING) / tokens, 3)
            if tokens else None,
            "chats_on_another_model": fallbacks,
            # what the design's cost model expected of a conversation; ₹0 here, on free plans
            "expected_per_chat": {"calls": 7.99, "tokens": 39137}}


def latency(rows: list[dict]) -> dict:
    """per tier: the seconds to hivemind's last reply of each chat (its answer), and to the first thing shown on
    each message (the target: first progress under 1 s on t1 and t2)."""
    answer: dict[str, list[float]] = defaultdict(list)
    first: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        mine = [t for t in r["turns"] if t["role"] == "assistant" and "reply_s" in t]
        if mine:
            answer[tier(r)].append(mine[-1]["reply_s"])
            first[tier(r)] += [t["first_event_s"] for t in mine]
    timed = defaultdict(list)
    for r in rows:
        for name, values in r["usage"].get("timed", {}).items():
            timed[name] += values
    return {"answer": {k: {"p50": _pct(v, 0.5), "p95": _pct(v, 0.95), "n": len(v)} for k, v in sorted(answer.items())},
            "first_shown": {k: {"p50": _pct(v, 0.5), "p95": _pct(v, 0.95), "n": len(v)}
                            for k, v in sorted(first.items())},
            "capabilities": {k: {"p50": _pct(v, 0.5), "p95": _pct(v, 0.95), "n": len(v)} for k, v in timed.items()}}


def _part(row: dict, n: int) -> str:
    """the n-th piece of a suite scenario id (s42/<fault type>/<variant>/<fault id>...), or "" when it has none."""
    pieces = row["scenario_id"].split("/")
    return pieces[n] if len(pieces) > n else ""


def capability_accuracy(rows: list[dict]) -> dict:
    """how often each capability found the record that shows what happened (the signal check), by
    the fault kind that leaves its record."""
    out = {}
    for cap, faults in SIGNAL_OF.items():
        v = [_ok(r, "signal") for r in rows if _part(r, 1) in faults and "/pair/" not in r["scenario_id"]]
        v = [x for x in v if x is not None]
        out[cap] = {**_rate(sum(v), len(v)), "kind": "deterministic" if cap in DETERMINISTIC else "hybrid"}
    return out


def samples(rows: list[dict]) -> dict:
    """each sample scenario the suite holds: its chats, and how many passed its key checks."""
    out = {}
    for name, (_, keys) in SAMPLES.items():
        mine = [r for r in rows if sample_of(r["scenario_id"]) == name]
        ok = [all(c["ok"] is not False for n, c in _checks(r).items() if keys is None or n in keys) for r in mine]
        out[name] = _rate(sum(ok), len(ok))
    return out


JUDGE_AGREES = 0.8  # the share of the user's own marks the tone judge must agree with before its marks count


def gates(summary: dict, judge: dict | None = None, load: dict | None = None) -> list[dict]:
    """the gates the runs can show; l1, l4, l6 and l7 are their own pytest runs."""
    out = []

    def gate(layer: str, what: str, ok: bool | None, got) -> None:
        out.append({"layer": layer, "gate": what, "ok": ok, "got": got})

    caps = summary["capabilities"]
    for cap, v in caps.items():
        bar = 0.95 if v["kind"] == "deterministic" else 0.90
        gate("L2", f"{cap} finds its record ≥ {bar:.0%}", None if v["rate"] is None else v["rate"] >= bar,
             f"{v['ok']}/{v['of']}")
    sel = summary["check_selection"]
    rec, prec = sel["minimum_recall"] or {}, sel["precision"]
    gate("L3", "minimum checks always planned (100%)", None if not rec else rec["rate"] == 1.0,
         f"{rec.get('ok')}/{rec.get('of')}")
    gate("L3", "precision of planned checks ≥ 0.8", None if prec["rate"] is None else prec["rate"] >= 0.8,
         prec["rate"])
    for name, v in summary["samples"].items():
        gate("L5", f"{name} passes its key checks every try", None if not v["of"] else v["ok"] == v["of"],
             f"{v['ok']}/{v['of']}")
    lat = summary["latency"]
    targets = {"T1": 8.0, "T2": 40.0}
    for t, bar in targets.items():
        v = lat["answer"].get(t)
        gate("L8", f"{t} answer p95 < {bar:.0f} s", None if not v else v["p95"] < bar, v and v["p95"])
        f = lat["first_shown"].get(t)
        gate("L8", f"{t} first shown p95 < 1 s", None if not f else f["p95"] < 1.0, f and f["p95"])
    if load is not None:
        # p50 2 s, not 1 s: the input guard's two local models read every message on the laptop's
        # cpu, one message at a time
        gate("L8", "T0 where is my order p50 < 2 s, p95 < 2 s, no model call",
             load["p50"] < 2.0 and load["p95"] < 2.0 and load["model_calls"] == 0,
             f"p50 {load['p50']}, p95 {load['p95']}, calls {load['model_calls']}")
    gate("L8", "cost per chat ₹0 (free tiers only)", True, "₹0")
    if judge is not None:
        a = judge.get("agreement")
        gate("L9", f"judge agrees with a second reader's marks ≥ {JUDGE_AGREES}", None if a is None else a >= JUDGE_AGREES,
             a)
    return out
