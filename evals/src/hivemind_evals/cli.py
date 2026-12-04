"""hm-evals: the scenario lists, the small, hard and photo sets, and the b.6 comparison.

    hm-evals scenarios                    list the small set (rebuilds the evaluation database; no model)
    hm-evals small [--customer scripted]  run the small set once each (real models: sends made-up chat text to
                                          google for hivemind, to groq for the simulated customer, and to
                                          groq when the case lead's model is busy)
    hm-evals b6                           run the b.6 comparison (real models, as above)
    hm-evals hard [--customer scripted]   run the hard set once each (real models, as above)
    hm-evals photos [--customer scripted] run the photo set once each (real models, as above, and each photo to
                                          google for the media analyst)
    hm-evals photo-scenarios              list the photo set (no model)
    hm-evals review [--set small hard photos] [--customer simulated]
                                          the reviewer check (phase 4.4): each set with the reviewer on, then the
                                          gated scenarios again with it off, on a rebuilt database (real models, as
                                          above, and to groq for the reviewer); scripted customer by default
    hm-evals flags                        false flags: the risk band of one claim of every customer, honest ones
                                          against ring members (no model)
    hm-evals leads --model P:M [--runs 3] the case-lead test: the hard set with the scripted customer, the case lead
                                          and the several-issue reconciler on one model with no fallback, the
                                          database rebuilt before each run (real models: google, and groq when P
                                          is groq)

every run first rebuilds its own database (hivemind_eval) from seed 42; the main database is never touched. the
report is written as json to --out and summed up on screen.
"""

import argparse
import json
import sys
from pathlib import Path

from hivemind_evals import harness, runner
from hivemind_evals.scenarios import opening as scenarios_opening


# the jobs --same-model puts on one model: the case lead and the baseline, so a b.6 run compares the shape alone
SAME_MODEL_JOBS = ("case_lead", "baseline_agent")
# the jobs the case-lead test puts on the model under test: the planning jobs of record 013
LEAD_JOBS = ("case_lead", "reconciler_complex")


def same_model(models, pick: str, jobs_on_it: tuple[str, ...] = SAME_MODEL_JOBS):
    """models.toml's settings with the given jobs on one model (provider:model), and no fallback, so no call of
    those jobs goes to another model."""
    from dataclasses import replace

    provider, _, model = pick.partition(":")
    if not model or provider not in models.key_envs:
        raise SystemExit(f"the model must be provider:model with a provider in models.toml, not {pick!r}")
    jobs = {**models.jobs}
    for name in jobs_on_it:
        jobs[name] = replace(jobs[name], provider=provider, model=model, fallback=None, fallback_provider=None,
                             chain=())
    return replace(models, jobs=jobs)


def _router(pick: str | None = None, jobs_on_it: tuple[str, ...] = SAME_MODEL_JOBS):
    from hivemind_agents import settings, tracing
    from hivemind_agents.llm import ModelRouter

    models = settings.load_models()
    return ModelRouter(same_model(models, pick, jobs_on_it) if pick else models,
                       tracing.Tracer(tracing.make_provider(None)))


def _only(values: list[str] | None) -> list[tuple[str, str]] | None:
    return [tuple(v.split("/", 1)) for v in values] if values else None  # type: ignore[misc]


def _show(summary: dict) -> None:
    print(f"\n{summary['system']}: {summary['passed']}/{summary['scenarios']} scenarios passed every check")
    if summary["not_run"]:
        print(f"  not run (the simulated customer's model failed): {', '.join(summary['not_run'])}")
    for name, score in summary["checks"].items():
        print(f"  {name:16} {score}")
    print(f"  false corroborations {summary['false_corroborations']}, wrong orders {summary['wrong_orders']}, "
          f"questions {summary['questions']}")
    print(f"  model calls {summary['model_calls']}, tokens {summary['tokens']}, seconds {summary['seconds']}")


SETS = ("small", "hard", "photos")


def _flags(out: str) -> None:
    from hivemind_evals import flags

    harness.prepare()
    found = flags.bands(harness.EVAL_DB, harness.business(harness.EVAL_DB))
    summary = flags.summary(found)
    Path(out).write_text(json.dumps({"command": "flags", "summary": summary,
                                     "customers": [vars(b) for b in found]}, indent=2), encoding="utf-8")
    for key in ("customers", "honest", "ring_members", "honest_high", "honest_elevated", "honest_high_by_persona",
                "honest_elevated_by_persona", "ring_high", "honest_flag_signals"):
        print(f"  {key:28} {summary[key]}")
    print(f"\nreport: {out}")


def _review(args) -> None:
    llm = _router()
    sets, results = [], []
    for name in args.sets:
        harness.prepare()
        chosen = runner.load_scenarios(harness.EVAL_DB, hard=name == "hard", photos=name == "photos")
        on = runner.run_chats(chosen, llm, "hivemind", args.customer, harness.EVAL_DB, pause_s=args.pause)
        again = [s for s in chosen if s.scenario_id in set(runner.gated(on))]
        harness.prepare()  # the same data, with no case of the first run
        off = runner.run_chats(again, llm, runner.REVIEW_OFF, args.customer, harness.EVAL_DB, pause_s=args.pause)
        on.system, off.system = f"{name}: with the reviewer", f"{name}: without (gated only)"
        check = runner.review_check(on, off)
        sets.append({"set": name, "scenarios": [s.to_json() for s in chosen], "review_check": check})
        results += [on, off]
        print(f"\n{name}: {check['gated']} gated of {len(chosen)}; " + ", ".join(
            f"{v} {check[v]}" for v in runner.REVIEW_VERDICTS))
    report = {"command": "review", "sets": sets,
              "results": [{"summary": r.summary(), "grades": [g.to_json() for g in r.grades],
                           "transcripts": r.transcripts} for r in results]}
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    for r in results:
        _show(r.summary())
    print(f"\nreport: {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="hm-evals")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("scenarios", help="list the small set")
    small = sub.add_parser("small", help="run the small set once each")
    small.add_argument("--customer", choices=("simulated", "scripted"), default="simulated")
    small.add_argument("--only", nargs="*", help="fault/variant, for example missing_item/store_miss")
    small.add_argument("--out", default="evals-small.json")
    b6 = sub.add_parser("b6", help="hivemind against minimum plan only and the single-agent baseline")
    b6.add_argument("--only", nargs="*")
    b6.add_argument("--out", default="evals-b6.json")
    b6.add_argument("--pause", type=float, default=0.0, help="seconds between scenarios, for a per-minute limit")
    b6.add_argument("--same-model", metavar="PROVIDER:MODEL",
                    help="the case lead and the baseline on one model, no fallback: google:gemini-3.5-flash-lite")
    hard = sub.add_parser("hard", help="run the hard set once each")
    hard.add_argument("--customer", choices=("simulated", "scripted"), default="simulated")
    hard.add_argument("--out", default="evals-hard.json")
    hard.add_argument("--pause", type=float, default=0.0)
    leads = sub.add_parser("leads", help="the case-lead test on one model")
    leads.add_argument("--model", required=True, metavar="PROVIDER:MODEL")
    leads.add_argument("--runs", type=int, default=3)
    leads.add_argument("--pause", type=float, default=0.0)
    leads.add_argument("--out", default="evals-leads.json")
    sub.add_parser("hard-scenarios", help="list the hard set")
    photo_set = sub.add_parser("photos", help="run the photo set once each (blueprint s18, the fraud-vs-refund demo)")
    photo_set.add_argument("--customer", choices=("simulated", "scripted"), default="simulated")
    photo_set.add_argument("--only", nargs="*")
    photo_set.add_argument("--out", default="evals-photos.json")
    photo_set.add_argument("--pause", type=float, default=0.0)
    sub.add_parser("photo-scenarios", help="list the photo set")
    review = sub.add_parser("review", help="the reviewer check: gated scenarios with the reviewer on, then off")
    review.add_argument("--set", nargs="*", choices=SETS, default=list(SETS), dest="sets")
    review.add_argument("--customer", choices=("simulated", "scripted"), default="scripted")
    review.add_argument("--pause", type=float, default=0.0)
    review.add_argument("--out", default="evals-review.json")
    flags_cmd = sub.add_parser("flags", help="false flags of the risk check on honest customers (no model)")
    flags_cmd.add_argument("--out", default="evals-flags.json")
    args = parser.parse_args()

    if args.command == "flags":
        return _flags(args.out)
    if args.command == "review":
        return _review(args)
    harness.prepare()
    is_hard = args.command in ("hard", "leads", "hard-scenarios")
    chosen = runner.load_scenarios(harness.EVAL_DB, _only(getattr(args, "only", None)), hard=is_hard,
                                   photos=args.command in ("photos", "photo-scenarios"))
    if args.command in ("scenarios", "hard-scenarios", "photo-scenarios"):
        for s in chosen:
            for p in s.parts():
                print(f"{p.scenario_id:40} {p.case_type:22} {p.order_id}  names it by {p.names_order_by}"
                      + ("" if p.names_items else ", no item named") + (f", holds {p.photo_id}" if p.photo else ""))
            print(f"  says: {scenarios_opening(s)}")
        return

    if args.command == "leads":
        llm = _router(args.model, LEAD_JOBS)
        results = []
        for n in range(args.runs):
            if n:
                harness.prepare()  # each run starts from the same data, with no case of the last run
            result = runner.run_chats(chosen, llm, "hivemind", "scripted", harness.EVAL_DB, pause_s=args.pause)
            result.system = f"{args.model} run {n + 1}"
            results.append(result)
    elif args.command in ("hard", "photos"):
        llm = _router()
        results = [runner.run_chats(chosen, llm, "hivemind", args.customer, harness.EVAL_DB, pause_s=args.pause)]
    elif args.command == "small":
        llm = _router()
        results = [runner.run_chats(chosen, llm, "hivemind", args.customer, harness.EVAL_DB)]
    else:
        llm = _router(args.same_model)
        chosen = runner.b6_scenarios(chosen)
        results = []
        for system in runner.SYSTEMS:
            harness.prepare()  # each system starts from the same data, with no case of another
            if system == "baseline":
                results.append(runner.run_baseline(chosen, llm, harness.EVAL_DB, args.pause))
            else:
                results.append(runner.run_chats(chosen, llm, system, "scripted", harness.EVAL_DB,
                                                pause_s=args.pause))
    report = {"command": args.command, "same_model": getattr(args, "same_model", None),
              "lead_model": getattr(args, "model", None),
              "scenarios": [s.to_json() for s in chosen],
              "results": [{"summary": r.summary(), "grades": [g.to_json() for g in r.grades],
                           "transcripts": r.transcripts} for r in results]}
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    for r in results:
        _show(r.summary())
    print(f"\nreport: {args.out}")
    sys.exit(0)


if __name__ == "__main__":
    main()
