"""hm-evals: the scenario lists, the small, hard and photo sets, and the comparison with a single agent.

    hm-evals scenarios                    list the small set (rebuilds its own copy of the data; no model)
    hm-evals small [--customer scripted]  run the small set once each (real models: sends made-up chat text to
                                          google for hivemind, and to groq or nvidia for the simulated customer)
    hm-evals compare                      hivemind against one agent that does everything (real models, as above)
    hm-evals hard [--customer scripted]   run the hard set once each (real models, as above)
    hm-evals photos [--customer scripted] run the photo set once each (real models, as above, and each photo to
                                          google for the media analyst)
    hm-evals photo-scenarios              list the photo set (no model)
    hm-evals review [--set small hard photos] [--customer simulated]
                                          the reviewer check: each set with the reviewer on, then the
                                          gated scenarios again with it off, on a rebuilt database (real models, as
                                          above, and to groq for the reviewer); scripted customer by default
    hm-evals flags                        false flags: the risk band of one claim of every customer, honest ones
                                          against ring members (no model)

the full suite:
    hm-evals suite-scenarios [--seed N]   list the suite's scenarios (rebuilds its own copy of the data; no model)
    hm-evals suite [--tries 4] [--limit N] [--customer scripted] [--pii-models off]
                                          run what is missing of the suite, every scenario once and the repeat
                                          set (21) 4 times; --only: those scenarios, every try; a fresh database before
                                          every chat, the results added to evals-suite.jsonl; stops when a quota
                                          is used up, to go on another day (real models: google, groq and nvidia)
    hm-evals suite-report                 the suite's metrics and gates, from evals-suite.jsonl and the
                                          judge, agreement and load files when present (no model)
    hm-evals unseen [--limit N] [--pii-models off]
                                          run the unseen set once: customers, orders and wordings no fault was ever
                                          fixed on (real models, as the suite); sum it up with
                                          suite-report --in evals-unseen.jsonl
    hm-evals load [--pii-models off]      "where is my order" from 3 chats at once (no model: nothing is sent)
    hm-evals judge [--try 1]              the tone judge on one try of the suite's chats (real model: nvidia)
    hm-evals spot-check                   writes evals-spot-check.txt for the user to mark (no model)
    hm-evals agreement                    the judge on the sheet's chats, against the user's marks (real model: nvidia)
    hm-evals reviewer-planted [--at-most 8]
                                          the reviewer on real prompts from the suite, as they were and with a wrong
                                          thing planted (real model: groq, the reviewer's)

every run first rebuilds its own database (hivemind_eval) from seed 42 (the suite: from each scenario's seed); the
main database is never touched. a listing rebuilds hivemind_eval_list instead, so it never disturbs a
run. the report is written as json to --out and summed up on screen.
"""

import argparse
import io
import json
import sys
from pathlib import Path

from hivemind_evals import harness, runner
from hivemind_evals.scenarios import opening as scenarios_opening


def _router():
    from hivemind_agents import settings, tracing
    from hivemind_agents.llm import ModelRouter

    return ModelRouter(settings.load_models(), tracing.Tracer(tracing.make_provider(None)))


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


# the full suite

SUITE_OUT = "evals-suite.jsonl"
JUDGE_OUT = "evals-judge.json"
SHEET = "evals-spot-check.txt"
SHEET_ITEMS = "evals-spot-check-items.json"
AGREEMENT_OUT = "evals-agreement.json"
LOAD_OUT = "evals-load.json"
PLANTED_OUT = "evals-reviewer-planted.json"


def _finder(choice: str):
    if choice == "off":
        return None
    from hivemind_agents.cli import load_pii_finder

    return load_pii_finder()


def _suite(args) -> None:
    from hivemind_agents import settings
    from hivemind_agents.llm import ModelRouter
    from hivemind_evals import suite

    tracer, exporter = suite.memory_tracer()
    llm = ModelRouter(settings.load_models(), tracer)
    finder = _finder(args.pii_models)
    from hivemind_evals import screen

    out = suite.run(Path(args.out), llm, customer=args.customer, finder=finder, tries=args.tries, limit=args.limit,
                    only=set(args.only) if args.only else None, exporter=exporter, tracer=tracer,
                    say=lambda line: print(line, flush=True),
                    screen_dir=None if args.no_screen else screen.SCREEN_DIR)
    print(f"\nran {out.ran}; left {out.left}" + (f"; stopped: {out.stopped}" if out.stopped else ""))
    print(f"results: {args.out} (hm-evals suite-report to sum them up)")


def _unseen(args) -> None:
    from hivemind_agents import settings
    from hivemind_agents.llm import ModelRouter
    from hivemind_evals import suite, unseen
    from hivemind_evals.customer import SimulatedCustomer

    tracer, exporter = suite.memory_tracer()
    llm = ModelRouter(settings.load_models(), tracer)
    if args.write:
        kept = unseen.write_set(unseen.SET, llm, say=lambda line: print(line, flush=True))
        print(f"{kept} first messages in {unseen.SET}")
        return
    out = suite.run(Path(args.out), llm, tries=1, seeds=unseen.SEEDS, limit=args.limit, finder=_finder(args.pii_models),
                    exporter=exporter, tracer=tracer, say=lambda line: print(line, flush=True), load=unseen.load,
                    make_customer=lambda s: unseen.FirstWords(s, lambda s: SimulatedCustomer(s, llm)))
    print(f"\nran {out.ran}; left {out.left}" + (f"; stopped: {out.stopped}" if out.stopped else ""))
    print(f"results: {args.out} (hm-evals suite-report --in {args.out} to sum them up)")


def _screen_files(args) -> None:
    """the evaluation screen's results file from saved results, when no test runs; its plan is listed on the
    listing database, never on the one a test chats on"""
    from hivemind_evals import harness, scenarios, screen, suite

    if (screen.read(screen.SCREEN_DIR / screen.NOW) or {}).get("running"):
        print("a test is running and writes the screen's files itself")
        return
    plan = screen.plan_of(list(suite.planned(scenarios.SUITE_SEEDS, args.tries, None, harness.LISTING_DB)))
    rows = suite.read_rows(Path(args.input))
    data = screen.results(rows, plan, folder=Path(args.input).parent)
    if not screen.swap(screen.SCREEN_DIR / screen.RESULTS, data):
        raise SystemExit("could not write the screen's results file")
    print(f"{len(data['runs'])} chats of {len(plan)} planned: {screen.SCREEN_DIR / screen.RESULTS}")


def _causes(args) -> None:
    from hivemind_evals import screen

    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")  # a window that cannot show ₹ gets a question mark, not an error
    code = screen.ask_causes(screen.SCREEN_DIR, again=args.all)
    if code:
        raise SystemExit(code)


def _load_json(path: str):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _suite_report(args) -> None:
    from hivemind_evals import report, suite

    rows = suite.read_rows(Path(args.input))
    if not rows:
        raise SystemExit(f"no results in {args.input}: run hm-evals suite first")
    summary = report.summarize(rows)
    agreement = _load_json(args.agreement)
    load_run = _load_json(args.load)
    judged = _load_json(args.judge)
    gates = report.gates(summary, agreement, load_run)
    out = {"summary": summary, "tone": (judged or {}).get("summary"), "agreement": agreement, "load": load_run,
           "planted": (_load_json(args.planted) or {}).get("score"), "gates": gates}
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    pr, pk = summary["per_run_success"], summary["pass_k"]
    print(f"chats {summary['chats']} (graded {summary['graded']}); per-run success {pr['ok']}/{pr['of']} "
          f"({pr['rate']}); pass^{pk['k']} {pk['ok']}/{pk['of']} ({pk['rate']}) of "
          f"{pk['scenarios_with_all_tries']} scenarios with all tries")
    for key in ("routing", "duplicate_work"):
        v = summary[key]
        print(f"  {key:22} {v and v['ok']}/{v and v['of']}")
    sel = summary["check_selection"]
    print(f"  check selection: precision {sel['precision']['rate']}")
    ex = summary["check_execution"]
    print(f"  check execution: {ex['ok']}/{ex['of']} done ({ex['ended']})")
    pv = summary["policy_violations"]
    print(f"  policy violations: {pv['ok']}/{pv['of']} chats; over ₹{pv['over_rupees']}, under ₹{pv['under_rupees']}")
    ep = summary["error_propagation"]
    print(f"  error propagation: {ep['went_on_wrong']}/{ep['early_wrong']} went on wrong, {ep['caught']} caught")
    u = summary["usage"]
    print(f"  per chat: {u['per_chat']['calls']} calls, {u['per_chat']['tokens']} tokens")
    print("gates:")
    for g in gates:
        mark = {True: "pass", False: "FAIL", None: "n/a "}[g["ok"]]
        print(f"  {mark} {g['layer']} {g['gate']}: {g['got']}")
    print(f"\nreport: {args.out}")


def _judge(args) -> None:
    from hivemind_evals import judge, suite

    rows = suite.read_rows(Path(args.input))
    judged = judge.judge_rows(rows, _router(), args.which_try)
    summary = judge.tone_summary(judged)
    judge.save(Path(args.out), {"summary": summary, "judged": judged})
    print(f"judged {summary['judged']} (no answer {summary['no_answer']}): empathy yes {summary['empathy']}, "
          f"clarity yes {summary['clarity']}\nreport: {args.out}")


def _spot_check(args) -> None:
    from hivemind_evals import judge, suite

    items = judge.sheet_items(suite.read_rows(Path(args.input)))
    if not items:
        raise SystemExit(f"no chats in {args.input}: run hm-evals suite first")
    sheet = Path(args.sheet)
    if sheet.exists() and judge.read_marks(sheet):
        raise SystemExit(f"{args.sheet} already holds marks; move it away first so they are not lost")
    judge.write_sheet(items, sheet)
    judge.save(Path(args.items), items)
    print(f"wrote {args.sheet}: {len(items)} chats to mark (y or n after each question), then hm-evals agreement")


def _agreement(args) -> None:
    from hivemind_evals import judge

    items = json.loads(Path(args.items).read_text(encoding="utf-8"))
    marks = judge.read_marks(Path(args.sheet))
    if not marks:
        raise SystemExit(f"no marks in {args.sheet} yet")
    llm = _router()
    answers = {item["item"]: judge.judge(item["turns"], llm) for item in items if item["item"] in marks}
    result = judge.agreement(items, marks, answers)
    judge.save(Path(args.out), {**result, "answers": answers})
    print(f"marked {result['marked_items']} chats, {result['marks']} marks; agreement {result['agreement']}; "
          f"kappa {result['kappa']}\nreport: {args.out}")


def _planted(args) -> None:
    from hivemind_evals import planted, suite

    result = planted.run(suite.read_rows(Path(args.input)), _router(), args.at_most, args.pause)
    score = {k: v for k, v in result.items() if k != "asked"}
    Path(args.out).write_text(json.dumps({"score": score, "asked": result["asked"]}, indent=2, ensure_ascii=False),
                              encoding="utf-8")
    fa, rs = result["false_approval"], result["right_stopped"]
    print(f"false approvals {fa['approved']}/{fa['of']} ({fa['rate']}); right ones stopped {rs['stopped']}/{rs['of']} "
          f"({rs['rate']}); no answer {result['no_answer']}\nby kind {result['by_kind']}\nreport: {args.out}")


def _load(args) -> None:
    from hivemind_evals import load

    result = load.run(finder=_finder(args.pii_models))
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{result['messages']} messages, {result['at_once']} at once: p50 {result['p50']} s, p95 {result['p95']} s, "
          f"model calls {result['model_calls']}, replies {result['reply_kinds']}\nreport: {args.out}")


def _add_suite_commands(sub) -> None:
    listing = sub.add_parser("suite-scenarios", help="list the full suite")
    listing.add_argument("--seed", type=int, action="append", dest="seeds")
    run = sub.add_parser("suite", help="run what is missing of the full suite")
    run.add_argument("--tries", type=int, default=4)
    run.add_argument("--limit", type=int, help="stop after this many chats")
    run.add_argument("--only", nargs="*", help="scenario ids")
    run.add_argument("--customer", choices=("simulated", "scripted"), default="simulated")
    run.add_argument("--pii-models", choices=("on", "off"), default="on")
    run.add_argument("--out", default=SUITE_OUT)
    run.add_argument("--no-screen", action="store_true", help="write no files for the evaluation screen")
    new = sub.add_parser("unseen", help="run what is missing of the unseen set, once each")
    new.add_argument("--limit", type=int, help="stop after this many chats")
    new.add_argument("--pii-models", choices=("on", "off"), default="on")
    new.add_argument("--out", default="evals-unseen.jsonl")
    new.add_argument("--write", action="store_true", help="only write the first messages the set's file lacks")
    files = sub.add_parser("screen-files", help="the evaluation screen's results from saved ones (no model)")
    files.add_argument("--in", dest="input", default=SUITE_OUT)
    files.add_argument("--tries", type=int, default=4)
    causes = sub.add_parser("causes", help="mark whose fault each wrong chat was, one at a time")
    causes.add_argument("--all", action="store_true", help="ask again about the chats already marked")
    rep = sub.add_parser("suite-report", help="the suite's metrics and gates (no model)")
    rep.add_argument("--in", dest="input", default=SUITE_OUT)
    rep.add_argument("--judge", default=JUDGE_OUT)
    rep.add_argument("--agreement", default=AGREEMENT_OUT)
    rep.add_argument("--load", default=LOAD_OUT)
    rep.add_argument("--planted", default=PLANTED_OUT)
    rep.add_argument("--out", default="evals-suite-report.json")
    jd = sub.add_parser("judge", help="the tone judge on one try of the suite")
    jd.add_argument("--in", dest="input", default=SUITE_OUT)
    jd.add_argument("--try", type=int, default=1, dest="which_try")
    jd.add_argument("--out", default=JUDGE_OUT)
    sc = sub.add_parser("spot-check", help="write the sheet the user marks")
    sc.add_argument("--in", dest="input", default=SUITE_OUT)
    sc.add_argument("--sheet", default=SHEET)
    sc.add_argument("--items", default=SHEET_ITEMS)
    ag = sub.add_parser("agreement", help="the judge against the user's marks")
    ag.add_argument("--sheet", default=SHEET)
    ag.add_argument("--items", default=SHEET_ITEMS)
    ag.add_argument("--out", default=AGREEMENT_OUT)
    pl = sub.add_parser("reviewer-planted", help="the reviewer on right and planted wrong proposals")
    pl.add_argument("--in", dest="input", default=SUITE_OUT)
    pl.add_argument("--at-most", type=int, default=8)
    pl.add_argument("--pause", type=float, default=0.0, help="seconds between prompts, for a per-minute limit")
    pl.add_argument("--out", default=PLANTED_OUT)
    ld = sub.add_parser("load", help="where is my order from 3 chats at once (no model)")
    ld.add_argument("--pii-models", choices=("on", "off"), default="on")
    ld.add_argument("--out", default=LOAD_OUT)


SUITE_COMMANDS = {"suite": _suite, "unseen": _unseen, "suite-report": _suite_report, "judge": _judge,
                  "spot-check": _spot_check, "agreement": _agreement, "reviewer-planted": _planted, "load": _load,
                  "screen-files": _screen_files, "causes": _causes}


def _suite_listing(seeds: list[int] | None) -> None:
    from hivemind_evals import suite
    from hivemind_evals.scenarios import SUITE_SEEDS

    total = 0
    for seed in seeds or SUITE_SEEDS:
        chosen = suite.suite_scenarios(seed, harness.LISTING_DB)
        total += len(chosen)
        for s in chosen:
            print(f"{s.scenario_id:52} {s.case_type:26} {s.order_id or '-':12} {s.persona[:24]}")
            print(f"  says: {scenarios_opening(s)}")
    print(f"\n{total} scenarios")


def main() -> None:
    parser = argparse.ArgumentParser(prog="hm-evals")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("scenarios", help="list the small set")
    small = sub.add_parser("small", help="run the small set once each")
    small.add_argument("--customer", choices=("simulated", "scripted"), default="simulated")
    small.add_argument("--only", nargs="*", help="fault/variant, for example missing_item/store_miss")
    small.add_argument("--out", default="evals-small.json")
    compare = sub.add_parser("compare", help="hivemind against one agent that does everything")
    compare.add_argument("--only", nargs="*")
    compare.add_argument("--out", default="evals-compare.json")
    compare.add_argument("--pause", type=float, default=0.0, help="seconds between scenarios, for a per-minute limit")
    hard = sub.add_parser("hard", help="run the hard set once each")
    hard.add_argument("--customer", choices=("simulated", "scripted"), default="simulated")
    hard.add_argument("--out", default="evals-hard.json")
    hard.add_argument("--pause", type=float, default=0.0)
    sub.add_parser("hard-scenarios", help="list the hard set")
    photo_set = sub.add_parser("photos", help="run the photo set once each (the fraud-vs-refund demo)")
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
    _add_suite_commands(sub)
    args = parser.parse_args()

    if args.command in SUITE_COMMANDS:
        return SUITE_COMMANDS[args.command](args)
    if args.command == "suite-scenarios":
        return _suite_listing(args.seeds)

    if args.command == "flags":
        return _flags(args.out)
    if args.command == "review":
        return _review(args)
    listing = args.command in ("scenarios", "hard-scenarios", "photo-scenarios")
    harness.prepare(harness.LISTING_DB if listing else harness.EVAL_DB)
    is_hard = args.command in ("hard", "hard-scenarios")
    chosen = runner.load_scenarios(harness.LISTING_DB if listing else harness.EVAL_DB,
                                   _only(getattr(args, "only", None)), hard=is_hard,
                                   photos=args.command in ("photos", "photo-scenarios"))
    if listing:
        for s in chosen:
            for p in s.parts():
                print(f"{p.scenario_id:40} {p.case_type:22} {p.order_id}  names it by {p.names_order_by}"
                      + ("" if p.names_items else ", no item named") + (f", holds {p.photo_id}" if p.photo else ""))
            print(f"  says: {scenarios_opening(s)}")
        return

    if args.command in ("hard", "photos"):
        llm = _router()
        results = [runner.run_chats(chosen, llm, "hivemind", args.customer, harness.EVAL_DB, pause_s=args.pause)]
    elif args.command == "small":
        llm = _router()
        results = [runner.run_chats(chosen, llm, "hivemind", args.customer, harness.EVAL_DB)]
    else:
        llm = _router()
        chosen = runner.comparable(chosen)
        results = []
        for system in runner.SYSTEMS:
            harness.prepare()  # each system starts from the same data, with no case of another
            if system == "baseline":
                results.append(runner.run_baseline(chosen, llm, harness.EVAL_DB, args.pause))
            else:
                results.append(runner.run_chats(chosen, llm, system, "scripted", harness.EVAL_DB,
                                                pause_s=args.pause))
    report = {"command": args.command, "scenarios": [s.to_json() for s in chosen],
              "results": [{"summary": r.summary(), "grades": [g.to_json() for g in r.grades],
                           "transcripts": r.transcripts} for r in results]}
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    for r in results:
        _show(r.summary())
    print(f"\nreport: {args.out}")
    sys.exit(0)


if __name__ == "__main__":
    main()
