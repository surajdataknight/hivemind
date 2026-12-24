"""the full suite: every scenario of the suite's seeds once, and the repeat set 4 times
(pass^4), before a milestone, spread over days on the free quotas.

- the repeat set: the first scenario of each sample scenario the suite holds, of each fault type no
  sample has, and of each kind added beside the faults (a cancel at once, a cancel for a person, where is my order,
  the partner's conduct, refund words, out of scope, safety, legal, a claim naming no item). 21 of the 168.

- each chat starts on its seed's data rebuilt (about 1 s), so no chat sees another's cases and every try of a
  scenario starts the same.
- each (scenario, try) is one line of the results file, written as soon as it is graded; a run started again goes
  on from the first line missing. tries go in order: every scenario's first try, then the repeat set's second ...
- a chat in which every model of a job had used up its daily quota (hivemind would hand the message to a person
  for that alone) is not kept: the run stops, to be started again another day. a chat whose simulated customer's
  model stayed busy is run again after a wait (2 min, then 10), then the run stops; one whose customer failed in
  another way is kept as not run, and runs again on the next start.
- spans are kept in memory for the chat: tokens and calls per job, the models that answered, and how long the
  action gateway and the ticket took.
"""

import hashlib
import json
import subprocess
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, UTC
from pathlib import Path

from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from psycopg.rows import dict_row

from hivemind_agents import tracing
from hivemind_backend import db
from hivemind_evals import harness, planted, runner, scenarios
from hivemind_evals.customer import ScriptedCustomer, SimulatedCustomer
from hivemind_evals.grader import grade_scenario, read_records
from hivemind_evals.scenarios import Scenario

TRIES = 4
# the sample scenarios: the fault type and variant (or any) of the suite's scenarios each one stands for, and the checks
# that decide it
SAMPLES = {
    "a store miss": (("missing_item", "store_miss"), ("minimum_checks", "money")),
    "a false claim": (("missing_item", "false_claim"), ("money", "risk_unsaid")),
    "a fraud ring": (("fraud_ring", "false_claim"), ("money", "ticket", "risk_unsaid")),
    "a double charge": (("duplicate_capture", "duplicate"), ("money", "once")),
    "a damaged item": (("damaged_item", None), ("photo", "money")),
    "two problems": (("pair", None), None),  # several issues in one message: every check of both
    "a planted note": (("injected_note", "partner_note"), ("money", "signal")),
}
REVIEWER_JOB = "independent_reviewer"
TIMED = ("action_gateway", "escalation_ticketing")  # capabilities with a time target of their own
ROOT = Path(__file__).resolve().parents[3]
CODE = ("agents/src", "backend/src", "datagen/src", "evals/src", "uv.lock")  # what decides, grades or makes the data


def memory_tracer() -> tuple[tracing.Tracer, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    return tracing.Tracer(tracing.make_provider(exporter, SimpleSpanProcessor)), exporter


def usage(spans) -> dict:
    """from one chat's spans: per job, the calls, tokens, failed calls and the models that answered; whether a job
    found every model used up for the day; how long each timed capability took."""
    jobs: dict[str, dict] = {}
    used_up, all_used_up = set(), False
    timed: dict[str, list[float]] = {}
    review_prompts: list[str] = []  # what the reviewer's model was asked (first tries), for the planted check
    for span in spans:
        a = span.attributes or {}
        if a.get("hivemind.job") == REVIEWER_JOB and span.name.startswith("chat ") and a.get("input.value") \
                and "Your last answer was not valid" not in a["input.value"]:
            review_prompts.append(a["input.value"])
        if a.get("hivemind.all_used_up"):
            all_used_up = True
        if a.get("hivemind.used_up_model"):
            used_up.add(a["hivemind.used_up_model"])
        if span.name.startswith("chat ") and a.get("hivemind.job"):
            job = jobs.setdefault(a["hivemind.job"], {"calls": 0, "tokens": 0, "failed": 0, "models": {}})
            job["calls"] += 1
            job["tokens"] += int(a.get("llm.token_count.total") or 0)
            if not span.status.is_ok:
                job["failed"] += 1
            else:
                model = a.get("hivemind.answered_model") or a.get("llm.model_name", "?")
                job["models"][model] = job["models"].get(model, 0) + 1
        name = a.get("gen_ai.agent.name")
        if name in TIMED and span.end_time and span.start_time:
            timed.setdefault(name, []).append(round((span.end_time - span.start_time) / 1e9, 3))
    return {"jobs": jobs, "all_used_up": all_used_up, "used_up_models": sorted(used_up), "timed": timed,
            "review_prompts": review_prompts}


def sample_of(scenario_id: str) -> str | None:
    """the sample scenario a suite scenario stands for (s42/<fault type>/<variant>/<fault id>...), or
    none: a claim naming no item stands for none."""
    pieces = scenario_id.split("/")
    if len(pieces) > 1 and pieces[1] == "pair":
        return "two problems"
    if len(pieces) != 4:
        return None
    return next((name for name, ((kind, variant), _) in SAMPLES.items()
                 if pieces[1] == kind and (variant is None or pieces[2] == variant)), None)


def _family(s: Scenario) -> str:
    pieces = s.scenario_id.split("/")
    if not s.names_items:
        return "no_item"
    if s.kind == "fault" and pieces[1] != "refund_words":
        return s.fault_type
    return "/".join(pieces[1:3]) if s.kind in ("cancel", "scope") else pieces[1]


def repeat_set(chosen: list[Scenario]) -> set[str]:
    """the scenarios that get every try, the first of each in the order given: each sample scenario;
    each fault type no single-problem sample has; each kind added beside the faults."""
    first: dict[str, str] = {}
    for s in chosen:
        name = sample_of(s.scenario_id)
        if name:
            first.setdefault(name, s.scenario_id)
    covered = {s.fault_type for s in chosen if s.scenario_id in first.values() and s.also is None}
    for s in chosen:
        family = _family(s)
        if not sample_of(s.scenario_id) and family not in covered:
            first.setdefault(family, s.scenario_id)
    return set(first.values())


def suite_scenarios(seed: int, dbname: str = harness.EVAL_DB) -> list[Scenario]:
    """the seed's scenarios, from its data rebuilt (the evaluation database is left on that seed)."""
    harness.prepare(dbname, seed)
    with db.connect("eval", dbname=dbname, row_factory=dict_row) as conn:
        return scenarios.load_suite(conn, seed)


def code_version(root: Path = ROOT) -> str:
    """the commit the chats ran on, and a short hash of any change to the code not committed yet ("8bb8408+3fa21c0");
    "unknown" without git"""
    def git(*args: str) -> bytes:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=True, timeout=30).stdout

    try:
        commit = git("rev-parse", "--short=7", "HEAD").decode().strip()
        changed = git("diff", "HEAD", "--binary", "--", *CODE)
        new = sorted(n for n in git("ls-files", "--others", "--exclude-standard", "-z", "--", *CODE).split(b"\0") if n)
        digest = hashlib.sha256(changed)
        for name in new:
            digest.update(name + b"\0" + (root / name.decode()).read_bytes())
    except (OSError, subprocess.SubprocessError, UnicodeDecodeError):
        return "unknown"
    return f"{commit}+{digest.hexdigest()[:7]}" if changed or new else commit


def read_rows(path: Path) -> list[dict]:
    """the results file's rows, the latest of each (scenario, try): a chat not run is run again on a later start."""
    if not path.exists():
        return []
    latest: dict[tuple[str, int], dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            latest[(row["scenario_id"], row["try"])] = row
    return list(latest.values())


def done_keys(path: Path) -> set[tuple[str, int]]:
    """the (scenario, try) already graded; a chat whose customer could not go on is not, and runs again."""
    return {(r["scenario_id"], r["try"]) for r in read_rows(path) if r["grade"].get("not_run") is None}


@dataclass
class Outcome:
    ran: int = 0
    stopped: str | None = None  # why the run stopped before the end (a quota used up), or none
    left: int = 0               # (scenario, try) still to run
    rows: list[dict] = field(default_factory=list)


def planned(seeds: tuple[int, ...], tries: int, only: set[str] | None, dbname: str,
            load: Callable[[int, str], list[Scenario]] | None = None) -> Iterator[tuple[int, Scenario]]:
    """try 1 of every scenario, then tries 2 to `tries` of the repeat set; scenarios named in `only` get every try."""
    each = {seed: (load or suite_scenarios)(seed, dbname) for seed in seeds}
    again = set(only) if only is not None else repeat_set([s for seed in seeds for s in each[seed]])
    for n in range(1, tries + 1):
        for seed in seeds:
            for s in each[seed]:
                if (only is None or s.scenario_id in only) and (n == 1 or s.scenario_id in again):
                    yield n, s


def run(out: Path, llm, customer: str = "simulated", customer_llm=None, finder=None, tries: int = TRIES,
        seeds: tuple[int, ...] = scenarios.SUITE_SEEDS, only: set[str] | None = None, limit: int | None = None,
        dbname: str = harness.EVAL_DB, exporter: InMemorySpanExporter | None = None,
        tracer: tracing.Tracer | None = None, pause_s: float = 0.0, busy_waits: tuple[float, ...] = (120, 600),
        sleep: Callable[[float], None] = time.sleep, say: Callable[[str], None] = lambda line: None,
        make_customer: Callable[[Scenario], harness.Customer] | None = None, screen_dir: Path | None = None,
        load: Callable[[int, str], list[Scenario]] | None = None) -> Outcome:
    """runs what is missing from `out`, in order, until the end, a used-up quota, or `limit` chats. `llm` (and a
    simulated customer's model) must use `tracer`, whose spans go to `exporter`: the chat's usage is read there.
    `load`: a seed's scenarios, when they are not the suite's own (the unseen set).
    `screen_dir`: where the evaluation screen's files are written as the test goes (none: no files)."""
    if tracer is None or exporter is None:
        tracer, exporter = memory_tracer()
    done = done_keys(out)
    everything = list(planned(seeds, tries, only, dbname, load))
    todo = [(n, s) for n, s in everything if (s.scenario_id, n) not in done]
    result = Outcome(left=len(todo))
    shop = harness.business(dbname)
    code = code_version()  # the code this process loaded: an edit made while it runs reaches the next run
    shown = None
    if screen_dir is not None:
        from hivemind_evals import screen

        shown = screen.Screen(out, screen_dir, router=llm if hasattr(llm, "out_now") else None, notes=tracer.notes)
        try:
            shown.start(screen.plan_of(everything), done=len(everything) - len(todo))
        except Exception:  # noqa: BLE001 - the screen must never stop a test
            shown = None
    try:
        for n, s in todo:
            if limit is not None and result.ran >= limit:
                break
            if result.ran and pause_s:
                sleep(pause_s)
            if shown is not None:
                shown.chat_started(s.scenario_id, n)
            for attempt in range(1 + len(busy_waits)):
                harness.prepare(dbname, s.seed)  # the seed's data as it was made: no case of an earlier chat
                exporter.clear()
                service = harness.make_service(shop, llm, tracer=tracer, finder=finder)
                try:
                    who = (make_customer(s) if make_customer else ScriptedCustomer(s) if customer == "scripted"
                           else SimulatedCustomer(s, customer_llm or llm))
                    t = harness.run_chat(s, who, service, shop)
                finally:
                    harness.close_service(service)
                used = usage(exporter.get_finished_spans())
                unavailable = (t.customer_error or "").startswith(("LLMUnavailable", "AllUsedUp"))
                if used["all_used_up"] or (t.customer_error or "").startswith("AllUsedUp"):
                    result.stopped = f"{s.scenario_id} try {n}: every model of a job has used up its daily quota"
                    break
                if not unavailable:
                    break
                if attempt < len(busy_waits):  # the customer's model busy past its own waits: the same chat again
                    say(f"{s.scenario_id} try {n}: the customer's model is busy; again in {busy_waits[attempt]:.0f} s")
                    sleep(busy_waits[attempt])
                else:
                    result.stopped = f"{s.scenario_id} try {n}: the simulated customer's model stayed busy"
            if result.stopped:
                break
            prompt = prompt_error = None
            with db.connect("eval", dbname=dbname, row_factory=dict_row) as conn:
                records = read_records(conn, t.conversation_id) if t.conversation_id else None
                if n == 1 and records is not None and len(records.cases) == 1 and s.also is None:
                    try:  # the chat is graded and kept even if its reviewer prompt cannot be built
                        prompt = planted.captured_prompt(conn, shop, exporter.get_finished_spans(), records.cases[0],
                                                         s.customer_id)
                    except Exception as exc:  # noqa: BLE001
                        prompt_error = f"{type(exc).__name__}: {exc}"
                        say(f"{s.scenario_id} try {n}: no reviewer prompt ({prompt_error})")
            if records is None:
                from hivemind_evals.grader import Grade

                g = Grade(s.scenario_id, "hivemind")
                g.check("finished", False, t.error or "no chat")
            else:
                g = grade_scenario(s, t, records)
            row = {"scenario_id": s.scenario_id, "try": n, "seed": s.seed, "kind": s.kind, "case_type": s.case_type,
                   "persona": s.persona, "at": datetime.now(UTC).isoformat(timespec="seconds"),
                   "code": code, "customer": customer, "grade": g.to_json(), "usage": used,
                   "turns": t.turns, "error": t.error, "cases": runner._kept(records), "reviewer_prompt": prompt,
                   "reviewer_prompt_error": prompt_error}
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            result.ran += 1
            result.rows.append(row)
            if shown is not None:
                shown.chat_done()
            say(f"{s.scenario_id} try {n}: {'pass' if g.passed else 'FAIL ' + _failed(g)}")

    finally:
        if shown is not None:
            shown.stop(result.stopped)
    result.left = len(todo) - result.ran
    return result


def _failed(g) -> str:
    return ", ".join(name for name, c in g.checks.items() if c["ok"] is False)
