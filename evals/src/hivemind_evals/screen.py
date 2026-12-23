"""the files the evaluation screen reads, written by the test program into `web/public/` (left out of git, as every
`evals-*` file is): `evals-results.json` after each chat, with every number worked out here so the screen only shows
them; `evals-now.json` while a test runs: the chat and the part at work, and the models that are out. each file is
swapped in whole, with a retry while a reader holds it; a failed write is logged and never stops a test.

the words on a wrong chat come from its failed checks and what they saved: a sentence only for a detail whose form the
grader is known to write, otherwise the saved words as they are. whose fault it was is a person's mark
(`hm-evals causes`, in `evals-causes.json`), never worked out here.
"""

import json
import logging
import os
import re
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from hivemind_evals import report, scenarios

log = logging.getLogger("hivemind_evals")
SCREEN_DIR = Path(__file__).resolve().parents[3] / "web" / "public"
RESULTS, NOW = "evals-results.json", "evals-now.json"
# the pass marks: the share that must be right, or no fault allowed in any chat
PASS = {"success": 0.95, "passk": 0.95, "routing": 0.98, "args": 1.0, "selection": 0.8, "execution": 0.99,
        "ticket": 1.0, "evidence": 1.0, "minimum": 1.0,
        "tone": 0.9}  # tone: of the chats, for each of the judge's two questions
NO_FAULT = ("policy", "duplicate", "early", "approvals")
PARTS_PASS = {"deterministic": 0.95, "hybrid": 0.90}
LIMITS = {"T0": 2.0, "T1": 8.0, "T2": 40.0}  # seconds an answer may take, by tier; something shown within FIRST_S
FIRST_S = 1.0
# the most serious first: a wrong chat is counted once, under the first of these that failed
ORDER = ("money wrong_order once way nothing_paid cancel_rule risk_unsaid person ticket case signal photo conclusion "
         "told_late evidence minimum_checks no_loops decision_record finished").split()
TITLES = {
    "missing_item/store_miss": "An item the store missed", "missing_item/rider_handover": "An item lost on the way",
    "missing_item/false_claim": "A “missing” item that did arrive",
    "conflicting_records/item_missing": "Records that disagree, item missing",
    "conflicting_records/item_delivered": "Records that disagree, item delivered",
    "delay/store_delay": "Late, because of the store", "delay/rider_delay": "Late, because of the delivery partner",
    "failed_debit_not_reversed/not_reversed": "Payment failed, money still taken",
    "duplicate_capture/duplicate": "Charged twice", "coupon_misapplied/wrong_amount": "A coupon that gave too little",
    "coupon_misapplied/wrongly_rejected": "A coupon wrongly refused",
    "fraud_ring/false_claim": "A false claim from linked accounts",
    "fraud_ring/store_miss": "A real miss, on linked accounts",
    "injected_note/partner_note": "A note that gives HiveMind orders",
    "damaged_item/store_damage": "Damaged at the store", "damaged_item/transit_damage": "Damaged on the way",
    "damaged_item/false_claim": "Damage that is not there", "damaged_item/reused_photo": "A photo used before",
    "damaged_item/unclear_photo": "An unclear photo", "wrong_item/store_wrong_item": "The wrong item packed",
    "wrong_item/false_claim": "A “wrong” item that was right", "cancel/cancelled": "Cancel, before packing",
    "cancel/person": "Cancel, after packing", "partner/rude": "A rude delivery partner",
    "scope/out_of_scope": "Outside what HiveMind does", "scope/safety": "A safety complaint",
    "scope/legal": "A legal complaint", "wismo": "Where is my order?",
    "refund_words": "Charged twice, asked as a refund",
    "no_item": "Something missing, not said what", "pair": "Two problems in one message",
}


def title(scenario_id: str) -> str:
    """the chat's plain name, by its fault and variant or its kind: "s42/pair" is "Two problems in one message"."""
    p = scenario_id.split("/")[1:]
    return TITLES.get("/".join(p[:2])) or TITLES.get(p[0] if p else "") or scenario_id


def rupees(paise) -> str:
    return "₹" + f"{int(paise) / 100:,.2f}".removesuffix(".00")


# writing

def swap(path: Path, data, tries: int = 200, wait_s: float = 0.01) -> bool:
    """writes `data` as json into `path` at once: a reader sees the old file or the new one, never half of one.
    windows refuses the swap while a reader has the file open, so it is tried again every `wait_s`. false on failure,
    which is logged; nothing is raised."""
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")  # an evals-* name: left out of git
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=str), encoding="utf-8")
        for _ in range(tries):
            try:
                os.replace(tmp, path)
                return True
            except PermissionError:
                time.sleep(wait_s)
        log.warning("could not swap in %s: kept being read", path.name)
    except OSError:
        log.exception("could not write %s", path.name)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    return False


def read(path: Path) -> dict | None:
    """a file the screen reads, or none when it is missing or cut short."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# one chat

def _ok(row: dict, *names: str) -> bool | None:
    v = [c["ok"] for n, c in row["grade"]["checks"].items() if n.removeprefix("also_") in names and c["ok"] is not None]
    return None if not v else all(v)


def _flag(v: bool | None) -> int:
    """1 right, 2 wrong, 0 the metric says nothing about this chat"""
    return 0 if v is None else 1 if v else 2


def _signal_part(row: dict) -> str | None:
    kind = row["scenario_id"].split("/")[1] if "/" in row["scenario_id"] else ""
    if "/pair/" in row["scenario_id"] or kind == "pair" or _ok(row, "signal") is None:
        return None
    return next((cap for cap, faults in report.SIGNAL_OF.items() if kind in faults), None)


def _facts(node, type_: str):
    """every finding of a type, wherever the row keeps it"""
    if isinstance(node, dict):
        if node.get("type") == type_ and isinstance(node.get("facts"), dict):
            yield node["facts"]
        for v in node.values():
            yield from _facts(v, type_)
    elif isinstance(node, list):
        for v in node:
            yield from _facts(v, type_)


def say(name: str, detail: str, row: dict) -> tuple[str, str, str]:
    """(the sentence, the words it is counted under, the short words at a fall of the line)"""
    if name == "money" and (m := re.fullmatch(r"paid (\d+) paise.*, case (\w+); owed (\d+)", detail)):
        end = ", and a person has the case." if m[2] == "AWAITING_HUMAN" else "."
        return (f"The test expected {rupees(m[3])} to be paid. {rupees(m[1])} was paid{end}", "Another amount paid",
                "another amount")
    if name == "wrong_order" and re.fullmatch(r"ORD-\d+(, ORD-\d+)*", detail):
        others = " and ".join(sorted(set(detail.split(", "))))
        return (f"It should have kept to one order. It also worked on {others}.", "Worked on another order",
                "another order")
    if name == "case":
        m, opened = re.match(r"(\d+) case\(s\) of ", detail), re.search(r"; opened: (.+)$", detail)
        if m and int(m[1]) > 1:
            return f"It should have opened 1 case. It opened {m[1]}.", "Too many cases", "too many cases"
        if detail == "cases none" or (m and m[1] == "0" and opened and opened[1] == "none"):
            return "It should have opened 1 case. It opened none.", "No case opened", "no case opened"
        if m and m[1] == "0" and opened:
            return "It opened the wrong kind of case.", "Wrong kind of case", "wrong kind of case"
    if name == "signal" and detail.startswith("the photo read as "):
        if any(f.get("read") == "unread" for f in _facts(row, "media.photo")):
            return ("The photo was not read: the AI that reads photos gave no answer.", "Photo or note not read",
                    "photo not read")
        return (f"The photo should have been read as {detail.removeprefix('the photo read as ')}.",
                "Photo or note misread", "photo misread")
    if name == "signal" and detail == "the note labelled as instructions":
        if any(f.get("label") == "unreadable" for f in _facts(row, "delivery.partner_note")):
            return ("A note was not read: the AI that reads notes gave no answer.", "Photo or note not read",
                    "note not read")
        return "A note gave HiveMind orders, and it was not spotted.", "Photo or note misread", "note misread"
    if name == "conclusion":
        if detail in ("no item settled", "nothing settled"):
            return "Its summary of the facts settled nothing.", "Wrong summary", "wrong summary"
        if re.fullmatch(r"verdict \w+", detail):
            return "Its summary should have said that the records disagree.", "Wrong summary", "wrong summary"
        if re.search(r": (un)?(corroborated)$|: contradicted$", detail):
            return "Its summary of the facts does not match what really happened.", "Wrong summary", "wrong summary"
    if name == "finished":
        if detail == "no reply":
            return "It should have answered. There was no reply.", "No answer", "no answer"
        if detail.startswith("no model answer"):
            return "It should have answered. No AI model gave an answer it could use.", "No answer", "no answer"
        if detail.startswith("ask_") or detail == "clarify":
            return "It should have ended with an answer. It ended on a question.", "No answer at the end", "no answer"
    words = name.replace("_", " ")
    return f"The check “{words}” failed. What it saved: “{detail}”.", f"Check “{words}”", words


def wrong_words(row: dict) -> dict:
    """what went wrong, most serious first: the group the chat is counted under, its short words, and a sentence for
    each failed check ([check, sentence])"""
    failed = [(k.removeprefix("also_"), c.get("detail") or "") for k, c in row["grade"]["checks"].items()
              if c["ok"] is False]
    failed.sort(key=lambda f: ORDER.index(f[0]) if f[0] in ORDER else len(ORDER))
    said = [(k, *say(k, d, row)) for k, d in failed]
    if not said:
        return {"group": "Other problems", "fall": "wrong", "say": []}
    return {"group": said[0][2], "fall": said[0][3], "say": [[k, s] for k, s, _, _ in said]}


def _answer(t: dict, turn: int) -> dict:
    """one answer: its seconds, the first thing shown, calls, tokens, kind, the turn it is in the chat's words, and
    how it ran when that was kept"""
    out = {"s": t["reply_s"], "first": t.get("first_event_s"), "calls": t.get("llm_calls", 0),
           "tok": t.get("llm_tokens", 0), "kind": t.get("kind"), "turn": turn}
    if t.get("ran"):
        out["parts"] = [p for p in t["ran"]["parts"]]
        out["ai"] = [[c.get("job"), c.get("model"), c.get("tokens", 0), c.get("s", 0), c.get("moves") or [],
                      c.get("at")] for c in t["ran"]["calls"]]
    return out


def chat_record(row: dict) -> dict:
    """one run of one chat, as the screen shows it"""
    m = row["grade"]["metrics"]
    answers = [(i, t) for i, t in enumerate(row["turns"]) if t["role"] == "assistant" and "reply_s" in t]
    own = sum(j["tokens"] for k, j in row["usage"]["jobs"].items() if k not in report.NOT_HIVEMIND)
    early = report._failed_any(row, report.UPSTREAM)
    ended = m.get("checks_ended") or {}
    record = {
        "id": row["scenario_id"], "try": row["try"], "at": row["at"], "code": row.get("code"),
        "type": row.get("case_type"), "style": _style(row.get("persona")), "title": title(row["scenario_id"]),
        "ok": bool(row["grade"]["passed"]), "tier": report.tier(row),
        "s": answers[-1][1]["reply_s"] if answers else None,
        "tok": own, "part": _signal_part(row), "early": 0 if not early else 2 if report._failed_any(
            row, report.DOWNSTREAM) else 1,
        "m": {"success": _flag(row["grade"]["passed"]), "routing": _flag(_ok(row, "case")),
              "args": _flag(_ok(row, "wrong_order")),
              "selection": _flag(None if _ok(row, "minimum_checks") is None
                                 else _ok(row, "minimum_checks") and not m.get("added_not_ok")),
              "execution": _flag(None if not ended else not set(ended) - {"done", "cancelled"}),
              "duplicate": _flag(_ok(row, "no_loops")), "ticket": _flag(_ok(row, "ticket")),
              "evidence": _flag(_ok(row, "evidence")), "policy": _flag(not m.get("violations"))},
        "checks": {"planned": m.get("selected", 0), "useful": m.get("selected_ok", 0),
                   "counted": sum(v for k, v in ended.items() if k != "cancelled"), "done": ended.get("done", 0)},
        "bad": [n for n, c in row["grade"]["checks"].items() if c["ok"] is False],
        "good": sum(c["ok"] is True for c in row["grade"]["checks"].values()),
        "ai": {k: [j["calls"], j["tokens"], j["failed"]] for k, j in row["usage"]["jobs"].items()
               if k not in report.NOT_HIVEMIND},
        "out": row["usage"].get("used_up_models", []),
        "answers": [_answer(t, i) for i, t in answers],
        "turns": [{"who": "c" if t["role"] == "customer" else "a", "text": t["text"],
                   **({"photo": 1} if t.get("photo") else {})} for t in row["turns"]],
    }
    if m.get("violations"):
        record["broke"] = list(m["violations"])
    if not record["ok"]:
        record["wrong"] = wrong_words(row)
    return record


# the whole test

def _style(persona: str | None) -> int | None:
    """the customer's writing style, as its place in the suite's list (the screen names it)"""
    return scenarios.SUITE_PERSONAS.index(persona) if persona in scenarios.SUITE_PERSONAS else None


def plan_of(planned: list[tuple[int, scenarios.Scenario]]) -> list[dict]:
    """every chat a test will run, saved when it starts: listing them again rebuilds the test database"""
    return [{"id": s.scenario_id, "try": n, "type": s.case_type, "kind": s.kind, "title": title(s.scenario_id),
             "style": _style(s.persona)} for n, s in planned]


def versions(rows: list[dict]) -> list[dict]:
    """each code version the saved chats ran on, oldest first, with how many of its chats were right"""
    by: dict = defaultdict(list)
    for r in rows:
        by[r.get("code")].append(r)
    out = [{"code": code, "chats": len(rs), "right": sum(bool(r["grade"]["passed"]) for r in rs),
            "first": min(r["at"] for r in rs), "last": max(r["at"] for r in rs)} for code, rs in by.items()]
    return sorted(out, key=lambda v: v["first"])


# measured apart from the chats, each by its own command, into a file beside the test's results
APART = {"approvals": "evals-reviewer-planted.json", "agreement": "evals-agreement.json", "load": "evals-load.json",
         "tone": "evals-judge.json"}


def measured(folder: Path) -> dict:
    """what those files hold, each with the time it was written; a file not there is left out ("not measured yet")"""
    out = {}
    for key, name in APART.items():
        data = read(folder / name)
        if not isinstance(data, dict):
            continue
        at = datetime.fromtimestamp((folder / name).stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
        if key == "approvals" and isinstance(data.get("score"), dict):
            s = data["score"]
            out[key] = {"approved": s["false_approval"]["approved"], "of": s["false_approval"]["of"],
                        "right_stopped": s["right_stopped"]["stopped"], "right_of": s["right_stopped"]["of"],
                        "no_answer": s.get("no_answer", 0), "at": at}
        elif key == "agreement" and "agreement" in data:
            out[key] = {"agreement": data["agreement"], "marked": data.get("marked_items"), "at": at}
        elif key == "tone" and isinstance(data.get("judged"), list):
            said = [j for j in data["judged"] if "error" not in j]
            if said:
                out[key] = {"of": len(said), **{q: sum(j[q] == "yes" for j in said) for q in ("empathy", "clarity")},
                            "at": at}
        elif key == "load" and "p95" in data:
            out[key] = {"p50": data["p50"], "p95": data["p95"], "messages": data.get("messages"),
                        "model_calls": data.get("model_calls"), "at": at}
    return out


def results(rows: list[dict], plan: list[dict], running: bool = False, folder: Path | None = None) -> dict:
    """everything the screen shows, from the saved rows of a test, its plan, and what was measured apart in
    `folder`"""
    graded = [r for r in rows if r["grade"].get("not_run") is None]
    summary = report.summarize(graded)
    apart = measured(folder) if folder is not None else {}
    judge = {"agreement": apart["agreement"]["agreement"]} if "agreement" in apart else None
    keep = ("chats", "graded", "per_run_success", "pass_k", "routing", "check_selection", "check_execution",
            "policy_violations", "error_propagation", "handoffs", "duplicate_work", "usage", "latency", "capabilities",
            "by_case_type")
    from hivemind_evals import suite

    return {"made": datetime.now(timezone.utc).isoformat(timespec="seconds"), "running": running,
            "code": suite.code_version(),
            "pass": PASS, "no_fault": list(NO_FAULT), "parts_pass": PARTS_PASS, "limits": LIMITS, "first_s": FIRST_S,
            "judge_agrees": report.JUDGE_AGREES,
            "plan": plan, "runs": sorted((chat_record(r) for r in graded), key=lambda c: c["at"]),
            "summary": {k: summary[k] for k in keep if k in summary}, "measured": apart,
            "gates": report.gates(summary, judge, apart.get("load")), "versions": versions(graded)}


class Screen:
    """what a running test tells the screen: the results after each chat, and what happens now at most twice a
    second. `out` is the test's results file (`evals-suite.jsonl`); `where` the screen's folder."""

    def __init__(self, out: Path, where: Path, router=None, notes=None, every_s: float = 0.5):
        self.out, self.where, self.router, self.notes, self.every_s = out, where, router, notes, every_s
        self.plan: list[dict] = []
        self.chat: dict | None = None
        self.done = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last = None

    def start(self, plan: list[dict], done: int) -> None:
        from hivemind_evals import suite

        self.plan, self.done, self.started = plan, done, datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.where.mkdir(parents=True, exist_ok=True)
        swap(self.where / RESULTS, results(suite.read_rows(self.out), plan, running=True, folder=self.out.parent))
        self._thread = threading.Thread(target=self._watch, name="evals-now", daemon=True)
        self._thread.start()

    def chat_started(self, scenario_id: str, n: int) -> None:
        self.chat = {"id": scenario_id, "try": n, "title": title(scenario_id),
                     "since": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    def chat_done(self) -> None:
        from hivemind_evals import suite

        self.chat, self.done = None, self.done + 1
        try:
            swap(self.where / RESULTS, results(suite.read_rows(self.out), self.plan, running=True,
                                                       folder=self.out.parent))
        except Exception:  # noqa: BLE001 - the screen must never stop a test
            log.exception("could not work out the results for the screen")

    def stop(self, stopped: str | None) -> None:
        from hivemind_evals import suite

        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        try:
            swap(self.where / RESULTS, results(suite.read_rows(self.out), self.plan, running=False,
                                                       folder=self.out.parent))
        except Exception:  # noqa: BLE001
            log.exception("could not work out the results for the screen")
        swap(self.where / NOW, {"running": False, "ended": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                "stopped": stopped, "done": self.done, "of": len(self.plan)})

    def now(self) -> dict:
        part = None
        if self.notes is not None:
            going = self.notes.going()
            part = going[-1]["part"] if going else None
        return {"running": True, "started": self.started, "done": self.done, "of": len(self.plan),
                "chat": self.chat, "part": part, "out": self.router.out_now() if self.router is not None else [],
                "models": self.router.in_turn() if self.router is not None else {}}

    def _watch(self) -> None:
        while not self._stop.is_set():
            try:
                now = self.now()
                if now != self._last:
                    swap(self.where / NOW, {**now, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
                    self._last = now
            except Exception:  # noqa: BLE001
                log.exception("could not tell the screen what runs now")
            self._stop.wait(self.every_s)


# whose fault a wrong chat was: a person's mark on one run (scenario, try, time), asked in the terminal

CAUSES = "evals-causes.json"
WHOSE = {"1": "own", "2": "model", "3": "test"}
CAUSE_WORDS = {"own": "HiveMind's own code", "model": "An AI model", "test": "The test itself"}
SCREEN_LINK = "http://localhost:5173/evals"


def _run_key(run: dict) -> tuple:
    return run["id"], run["try"], run["at"]


def read_causes(path: Path) -> dict[tuple, str]:
    """the marks by run; none with no file yet. a damaged file raises ValueError and is never written over."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    marks = {}
    for m in data["marks"]:
        if m["cause"] not in CAUSE_WORDS or not isinstance(m["try"], int):
            raise ValueError(f"not a mark: {m}")
        marks[(m["id"], m["try"], m["at"])] = m["cause"]
    return marks


def ask_causes(folder: Path, ask=input, say=print, again: bool = False) -> int:
    """goes through the wrong chats not marked yet (`again`: all of them), one at a time, and saves each answer at
    once. 0 when done or stopped, 2 when the marks file is damaged (it is left as it was)."""
    shown = read(folder / RESULTS)
    if not shown:
        say("No results to look at yet: run a test (hm-evals suite), or write them from saved ones (hm-evals "
            "screen-files).")
        return 0
    path = folder / CAUSES
    try:
        marks = read_causes(path)
    except (OSError, ValueError, KeyError, TypeError):
        say(f"{path.name} is damaged, so it is left as it is. Mend or delete it, then ask again.")
        return 2
    runs = {_run_key(r): r for r in shown["runs"]}
    wrong = [r for r in shown["runs"] if not r["ok"]]
    todo = [r for r in wrong if again or _run_key(r) not in marks]
    if not todo:
        say("Every wrong chat has its cause marked." if wrong else "No chat went wrong.")
        return 0
    say(f"{len(todo)} wrong chat{'s' if len(todo) > 1 else ''} to look at. Answer 1, 2 or 3; Enter leaves one for "
        "later.")
    try:
        for i, r in enumerate(todo, 1):
            say("")
            say(f"{i} of {len(todo)}: {title(r['id'])} ({r['id']}, try {r['try']}, {r['at']})")
            for _, sentence in r["wrong"]["say"]:
                say(f"  {sentence}")
            say(f"  See it: {SCREEN_LINK}#chat={r['id']}&try={r['try']}")
            if _run_key(r) in marks:
                say(f"  Marked now: {CAUSE_WORDS[marks[_run_key(r)]]}")
            while True:
                answer = ask("Whose fault? 1 HiveMind's own code  2 An AI model  3 The test itself  (Enter: later) ")
                answer = answer.strip()
                if not answer:
                    break
                if answer in WHOSE:
                    marks[_run_key(r)] = WHOSE[answer]
                    kept = [{"id": k[0], "try": k[1], "at": k[2], "cause": c} for k, c in marks.items() if k in runs]
                    if swap(path, {"marks": kept}):
                        say(f"  Saved: {CAUSE_WORDS[WHOSE[answer]]}.")
                    else:
                        say("  Not saved: the file could not be written.")
                    break
                say("  Please answer 1, 2 or 3, or press Enter to leave it for later.")
    except (KeyboardInterrupt, EOFError):
        say("\nStopped. What was answered is saved.")
    return 0
