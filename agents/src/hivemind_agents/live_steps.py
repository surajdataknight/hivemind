"""the live map's steps: what one customer message made hivemind do, part by part, each with why it went that way.

`tell` reads the parts a run recorded (live_map.py), in the order they started, and gives the steps the screen draws.
checks that ran side by side are one step. a step says what happened, who or what decided it, and one reason; what was
not used, and the reason as the case keeps it, come with it for a reader who asks for more. the words are fixed
(live_words.py) and filled from the records; no model explains a run afterwards.

steps are only ever added at the end. the words of a step may still change until it is done: some parts are told
together, and what a part found is known only when it ends.
"""

import json
from dataclasses import dataclass, field, replace
from typing import Any

from pydantic import ValidationError

from hivemind_agents import live_words as words
from hivemind_agents.capabilities.planner import MINIMUM
from hivemind_agents.capabilities.resolver import WALLET
from hivemind_agents.contracts import Finding
from hivemind_agents.live_words import CASE, CELL, NAME, listed, many, number, short
from hivemind_agents.wording import rupees

ALWAYS, WORDS, AI, FOUND, PERSON = ("Always goes this way", "The customer's words decided", "The AI decided",
                                    "The findings decided", "A person decides")
WITH_A_PERSON = ("AWAITING_HUMAN", "ESCALATED")
BOARD_LINES = 7
BUSY = {  # what a part is doing, shown until it is done
    "identity": "First, who is asking?", "guard": "Hiding private details", "intake": "Reading the message",
    "manager": "Opening the case", "lead": "Planning the checks", "scheduler": "Starting the checks",
    "reconciler": "Adding up what was found", "rules": "Working out what the rules allow",
    "router": "Who may say yes?", "planner": "Choosing how to put it right", "reviewer": "Getting a second opinion",
    "gateway": "Making the change", "ticket": "Writing the case file", "comm": "Writing the answer",
    "promo": "Comparing the coupon with the order", "policy": "Fetching the policy wording",
}


@dataclass
class PartRun:
    """one part of a run as its trace span recorded it."""

    name: str
    started: int                  # nanoseconds
    ended: int | None = None
    attributes: dict[str, Any] = field(default_factory=dict)  # known once it ended
    failed: bool = False
    tools: list[str] = field(default_factory=list)            # the business reads and writes it made
    asked: int = 0                                            # calls to a cloud model
    answered: int = 0

    def copy(self) -> "PartRun":
        return replace(self, tools=list(self.tools))

    def get(self, key: str, default: Any = None) -> Any:
        return self.attributes.get("hivemind." + key, default)

    def output(self) -> Any:
        """what the part gave, as an object; empty when it recorded none."""
        try:
            return json.loads(self.attributes.get("output.value") or "{}")
        except ValueError:
            return {}


@dataclass
class RunSeen:
    parts: list[PartRun]
    running: bool
    reply_kind: str | None = None  # set when the run answered the customer's message
    trouble: bool = False          # a model or the business did not answer, and the customer was told so
    ticket_error: bool = False     # a ticket could not be opened; it is tried again
    failed: bool = False           # the run broke off with no reply
    case_id: str | None = None     # the first case its reply was about


def tell(runs: list[RunSeen], moved_on: set[str] = frozenset()) -> tuple[list[dict], str | None]:
    """(the story's steps, who it waits for: person, customer or none). `moved_on`: cases that a later message of the
    chat carries on."""
    teller = _Teller(moved_on)
    for n, run in enumerate(runs):
        teller.run(n, run)
    return teller.steps, teller.waits()


class _Teller:
    def __init__(self, moved_on: set[str]):
        self.moved_on = moved_on
        self.steps: list[dict] = []
        self.with_person: list[str] = []  # the cases a person has to decide now
        self.asked_customer = False       # a person asked the customer something, and waits for the answer
        self.prefix, self.count = "r0", 0
        self.problems = 0
        self._new_problem({})

    def _new_problem(self, issue: dict) -> None:
        self.issue = issue
        self.case_open = self.spoken = self.scheduled = self.routed = False
        self.case_state: str | None = None
        self.plan: dict = {}
        self.ran: set[str] = set()         # the checks of this case that ran
        self.findings: list[Finding] = []
        self.names: dict[str, str] = {}    # sku -> the order line's name
        self.sheet: dict = {}
        self.rules: dict = {}
        self.no_answer: list[str] = []     # checks that did not finish
        self.stopped_early = False

    # a step

    def add(self, at: list[str], parts: list[PartRun], title: str = "", why: str = "", detail: str = "",
            by: str = ALWAYS,
            *, done: bool = True, **more: Any) -> dict:
        """`done`: false while what comes next may still change the words, though the parts have ended."""
        self.count += 1
        ended = all(p.ended for p in parts)
        failed = ended and any(p.failed for p in parts)
        state = "failed" if failed else "done" if ended and done else "running"
        if failed:
            title = f"{NAME[at[0]]} got no answer" if at[0] in NAME else "No answer came back"
            why, detail = "HiveMind stops here rather than guess.", "Something it needed did not come back."
        elif state == "running" and at and at[-1] in BUSY:
            title, why, detail, more = BUSY[at[-1]], "", "", {}
        step = {"id": f"{self.prefix}.{self.count}", "at": at, "state": state, "title": title, "why": why,
                "detail": detail, "by": by, "asks": [], "unused": [], "saved": "", "head": "", "board": [], "also": [],
                "ai": [], "person": False, "pays": False, "answers": False,
                "ms": ((max(p.ended for p in parts) - min(p.started for p in parts)) // 1_000_000
                       if parts and ended else None),
                **more}
        self.steps.append(step)
        return step

    @staticmethod
    def ai(cell: str, *parts: PartRun) -> list[str]:
        """the cell, when a cloud model was really asked in it."""
        return [cell] if any(p.asked for p in parts) else []

    # a run

    def run(self, n: int, run: RunSeen) -> None:
        self.prefix, self.count, first, self.run_case = f"r{n}", 0, len(self.steps), run.case_id
        self.problems = 0
        self._new_problem({})
        groups = _grouped(run.parts)
        for i, group in enumerate(groups):
            settled = i + 1 < len(groups) or not run.running
            getattr(self, "_" + group[0])(group[1], settled, groups[i + 1:])
        if run.running or run.failed:
            return
        if run.ticket_error:
            self.add(["ticket"], [], "The ticket could not be opened yet",
                     "The business did not take it. HiveMind keeps "
                     "the case file and tries again.", "The case is already marked for a person.", FOUND)
        if run.reply_kind is not None:
            self._answer(run, first)
        if self.with_person and not self.asked_customer and any(
                p.name == "escalation_ticketing" or p.get("case.state") in WITH_A_PERSON for p in run.parts):
            self._person()

    def _answer(self, run: RunSeen, first: int) -> None:
        """the reply lands with the last part that wrote to the customer; a ready-made one no part was seen writing gets
        its own step."""
        spoke = [s for s in self.steps[first:] if s["at"] == ["comm"]]
        if run.trouble or not self.spoken or not spoke:
            title, why, detail = _READY.get("trouble" if run.trouble else run.reply_kind or "", _READY["other"])
            self.add(["comm"], [], title, why, detail)
            spoke = [self.steps[-1]]
        spoke[-1]["answers"] = True

    def waits(self) -> str | None:
        if not set(self.with_person) - self.moved_on:
            return None
        return "customer" if self.asked_customer else "person"

    def _person(self) -> None:
        left = set(self.with_person) - self.moved_on
        self._person_done()
        self.add([], [], "A person in customer care decides" if left else "A person has the case",
                 "HiveMind can't go on until they answer." if left else "It goes on with the customer's next message.",
                 "The case is saved and waits as long as it takes. They can approve, reject or ask the customer a "
                 "question.",
                 PERSON, person=True, done=not left, head="Waiting for a person",
                 board=[_line("The case is saved here,"), _line("even if HiveMind restarts")],
                 unused=[["A refusal by HiveMind", "it never turns a claim down because of risk"]])

    def _person_done(self) -> None:
        for step in self.steps:
            if step["person"]:
                step["state"] = "done"

    # the front: who, what is private, what is wrong

    def _identity(self, parts: list[PartRun], settled: bool, after: list) -> None:
        self.add(["identity"], parts, "First, who is asking?",
                 "Without this, anyone could ask for a refund on someone else's order.",
                 "The sign-in is valid. From here on, HiveMind can open only this customer's own orders.")

    def _guard(self, parts: list[PartRun], settled: bool, after: list) -> None:
        found = {k: n for k, n in (parts[0].output().get("pii_found") or {}).items() if n}
        hidden = [many(n, *words.HIDDEN.get(k, (k.lower().replace("_", " "),))) for k, n in found.items()]
        self.add(["guard"], parts,
                 "Private details are hidden before the message leaves this machine" if hidden
                 else "Nothing private in this message",
                 f"A cloud AI may read the message next, so it only gets a stand-in for the {_kinds(found)}." if hidden
                 else "A cloud AI may read the message next, so private details are looked for first, on this machine.",
                 f"Hidden: {listed(hidden)}." if hidden else "Names, addresses, phone, card and bank numbers were "
                                                             "looked for.")

    def _read(self, parts: list[PartRun], settled: bool, after: list) -> None:
        """intake, the injection check beside it, and the settling of the first problem's order and items."""
        reader = next((p for p in parts if p.name == "intake_triage"), None)
        checker = next((p for p in parts if p.name == "input_guard"), None)
        triage = next((p for p in parts if p.name == "triage"), None)
        at = (["guard"] if checker else []) + (["intake"] if reader or not checker else [])
        read = reader.output() if reader else {}
        issue = (triage.output() if triage else {}) or next(iter(read.get("issues") or []), {})
        if triage:
            self._new_problem(issue)
            self.problems = 1
        ai = (self.ai("guard", checker) if checker else []) + (self.ai("intake", reader) if reader else [])
        label = (reader.get("injection.label") if reader else None) or "none"
        title, why, detail, by = self._reading(read, issue, reader, triage)
        if label != "none":
            detail += " The message also tries to give HiveMind orders, so a person will decide its case."
        elif checker and checker.asked:
            detail += " At the same moment, the guard's AI looked for a trick in it and found none."
        in_scope = bool(read.get("issues")) and not read.get("ask_again")
        self.add(at, parts, title, why, detail.strip(), by, ai=ai,
                 done=settled or bool(triage and triage.ended and in_scope),
                 unused=[["A fixed reply", "only for things HiveMind does not handle"]] if issue and in_scope else [])

    def _reading(self, read: dict, issue: dict, reader: PartRun | None, triage: PartRun | None) -> tuple[str, str, str,
                                                                                                         str]:
        if reader and reader.get("intake.unread"):
            return ("No AI could read this message today", "Every free model has used up its daily limit, and HiveMind "
                    "does not guess.", "The customer's own words go to a person.", FOUND)
        source, scope = read.get("source"), read.get("scope")
        how = {"button": "The customer pressed a button that already names it, so no AI had to read it.",
               "rule": "The message was plain enough for a fixed rule, so no AI had to read it."}.get(source or "", "")
        if read.get("ask_again"):
            return ("It doesn't answer the question yet",
                    "HiveMind asked something, and needs that answer before it can go "
                    "on.", how, WORDS)
        if read.get("language", "en") != "en":
            return "The message is not in English", "HiveMind can only handle English for now.", how, WORDS
        if scope in ("safety", "legal"):
            what = "someone's safety" if scope == "safety" else "a legal complaint"
            return (f"This is about {what}, so a person takes it", "An AI must not settle this kind of message.",
                    "No check runs and nothing is paid.", WORDS)
        if scope == "out_of_scope":
            return ("This is not something HiveMind handles",
                    "It only handles orders, payments, deliveries and coupons.",
                    how, WORDS)
        if scope == "small_talk" and not read.get("issues"):
            return ("No problem to solve in this one", "The customer left the problem." if read.get("stopped")
                    else "It is a greeting or a thank-you, not a request.", how, WORDS)
        if not issue:
            return "The message doesn't say what is wrong", "HiveMind asks instead of guessing.", how, WORDS
        what = CASE.get(issue.get("case_type", ""), "a problem")
        asks = triage.get("triage.asks") if triage else None
        facts = _named(issue)
        if asks:
            missing = {"order": "which order it is about", "items": "which item it is about",
                       "photo": "a photo of the damage",
                       "cancel": "a clear yes to cancelling", "coupon_code": "which coupon it is about"}.get(asks,
                                                                                                             "one "
                                                                                                             "detail")
            return (f"This is about {what}, but one thing is missing", f"HiveMind needs {missing}, and asks instead of "
                    "guessing.", " ".join(filter(None, [facts, how])), WORDS)
        if issue.get("follows"):
            wants = {"why": "The customer asks why.", "update": "The customer asks how it stands.",
                     "disagrees": "The customer disagrees with the outcome."}.get(issue.get("wants", ""), "")
            return (f"More about the same problem: {what}", wants or "It matches a problem this chat already has.",
                    " ".join(filter(None, [facts, how])), WORDS)
        if source in ("button", "rule"):
            return f"This is about {what}", how, facts, WORDS
        return f"The message becomes a clear problem: {what}", _read_why(issue, what), facts, WORDS

    def _next_problem(self, parts: list[PartRun], settled: bool, after: list) -> None:
        """a message with several problems: each is worked in turn."""
        part, self.problems = parts[0], self.problems + 1
        issue = part.output()
        self._new_problem(issue)
        asks, same = part.get("triage.asks"), part.get("triage.same_as_before")
        what = CASE.get(issue.get("case_type") or part.get("case_type") or "", "a problem")
        title = f"The next problem: {what}"
        why = ("One detail is missing, so its question waits at the end of the reply." if asks else
               "It is the same problem again, so it is worked only once." if same else
               "A chat can hold several problems, and each gets its own case.")
        self.add(["intake"], parts, title, why, _named(issue), WORDS)

    def _case(self, parts: list[PartRun], settled: bool, after: list) -> None:
        part = parts[0]
        if self.case_open:  # the case manager again, at the end: the case is left where its answer put it
            self.case_open = False
            self._closed(part)
            return
        self.case_open = True
        kind, order = self.issue.get("case_type", ""), self.issue.get("order_id")
        what = CASE.get(kind, "a problem")
        case_id, disputes = part.get("case_id"), part.get("case.disputes") or 0
        ends = next((g[1][0] for g in after if g[0] == "case"), None) if after and after[0][0] == "case" else None
        detail = f"Type: {what}." + (f" Order {order}." if order else "")
        unused: list = []
        by = WORDS
        if part.get("case.busy"):
            title, why, by = "This case is already being worked on", "Two runs on one case could pay twice.", FOUND
        elif ends is not None and ends.get("case.state") in WITH_A_PERSON and disputes >= 2:
            title, by = "The customer disagrees a second time", FOUND
            why = "After two outcomes, only a person may decide again."
        elif ends is not None and ends.get("case.state") in WITH_A_PERSON:
            title, by = "A person already has this case", FOUND
            why = "What the customer writes now is added to the same ticket, so nothing is looked up twice."
        elif part.get("case.opened") is None:
            title, by = "This case is already settled", FOUND
            why = "HiveMind says what was done; there is nothing new to check."
        else:
            title = "A case is opened" if part.get("case.opened") else "The same case goes on"
            why, unused = _path(kind)
            if disputes:
                came_back = ("disagrees with the last outcome" if self.issue.get("wants") == "disagrees" else
                             "came back to it")
                detail += f" The customer {came_back}, so it is looked at again."
        self.add(["manager"], parts, title, why, detail, by, unused=unused, saved=case_id or "", done=settled)

    def _closed(self, part: PartRun) -> None:
        self.case_state = part.get("case.state")
        case_id = part.get("case_id")
        if self.case_state in WITH_A_PERSON and case_id and case_id not in self.with_person:
            self.with_person.append(case_id)
        if part.get("case.not_moved") or self.case_state == "PENDING_SYSTEM":
            self.add(["manager"], [part], "The case is left open, not confirmed",
                     "The business stopped answering, so HiveMind "
                     "does not say it is done.", "It is tried again under the same key until the business confirms it.",
                     FOUND)

    # the short paths

    def _status(self, parts: list[PartRun], settled: bool, after: list) -> None:
        part, facts = parts[0], parts[0].output()
        at = ["order"] + (["delivery"] if "getOrderTrip" in part.tools or not part.ended else [])
        late = facts.get("late_by_min") or 0
        status = words.STATUS.get(facts.get("status", ""), "found")
        detail = f"The order is {status}."
        if late:
            cause = {"store": " Packing at the store held it up.", "delivery": " It was held up on the way."}
            came = "It came" if facts.get("status") in ("DELIVERED", "PARTIALLY_FULFILLED") else "It is"
            detail += f" {came} {many(late, 'minute')} late.{cause.get(facts.get('late_cause') or '', '')}"
        self.add(at, parts, "Two quick looks: the order and its trip" if len(at) > 1 else "One quick look at the order",
                 "The order says where it is now, and the trip says when it arrives.", detail,
                 unused=[["store", "only needed when an item is missing or wrong"]])
        if part.ended and not part.failed:
            self.spoken = True
            self.add(["comm"], [], "A ready-made sentence, filled in by code",
                     "The facts fill a fixed sentence, so no AI has to write it.",
                     f"What it says: the order is {status}.")

    def _coupon(self, parts: list[PartRun], settled: bool, after: list) -> None:
        found = parts[0].output()
        code, outcome = found.get("code") or "The coupon", found.get("outcome")
        cart, due = rupees(found.get("item_total_paise") or 0), rupees(found.get("due_discount_paise") or 0)
        got = rupees(found.get("applied_discount_paise") or 0)
        rule = words.COUPON_RULE.get(found.get("failed_rule") or "", "one of its terms was not met")
        title = {"unknown_code": f"There is no offer called {code}", "not_eligible": f"{code} did not fit this order",
                 "not_entered": f"{code} fits, but was never entered", "applied": f"{code} was applied in full",
                 "applied_too_little": f"{code} gave too little", "wrongly_rejected": f"{code} should have worked",
                 }.get(outcome or "", "The coupon is compared with the order")
        detail = {"unknown_code": "No offer with this code exists.", "not_eligible": f"{words.first_up(rule)}.",
                  "applied": f"It gave the full {got} off.", "applied_too_little": f"It gave {got}, but {due} was due.",
                  "wrongly_rejected": f"The order should have got {due} off.",
                  "not_entered": "It would have fitted, but it was not used at checkout."}.get(outcome or "", "")
        board = [_line(f"Cart: {cart}")]
        if outcome == "not_eligible" and found.get("failed_rule") == "min_cart":
            board.append(_line(f"Needed: {rupees(found.get('min_cart_paise') or 0)}"))
        if outcome not in ("unknown_code", None):
            board.append(_line(f"Due: {due}, got: {got}", strong=True))
        self.add(["promo"], parts, title,
                 "A coupon has fixed terms, so code can compare them with the order. No AI judges it.",
                 detail, head=code, board=board if outcome else [],
                 unused=[["lead", "a coupon always takes the same two looks, so there is nothing to plan"]])

    def _policy(self, parts: list[PartRun], settled: bool, after: list) -> None:
        refs = parts[0].output() or []
        self.add(["policy"], parts, "The business's own wording is fetched",
                 f"The reply has to explain {self.issue.get('coupon_code') or 'the offer'} by the terms as they are "
                 f"written.",
                 f"Used: {listed([str(r).split('@')[0].replace('_', ' ') for r in refs])}." if refs else "",
                 saved=", ".join(map(str, refs)))

    # the full path: plan, checks, what they add up to

    def _plan(self, parts: list[PartRun], settled: bool, after: list) -> None:
        part, before = parts[0], self.plan
        plan = part.output()
        again = bool(before)
        if plan:
            self.plan, self.scheduled = plan, False
        tasks = plan.get("tasks") or []
        refused = [(d[0], d[1]) for d in plan.get("dropped") or [] if d not in (before.get("dropped") or [])]
        known = {t["task_id"] for t in before.get("tasks") or []}
        added = [t for t in tasks if not t["mandatory"] and t["task_id"] not in known]
        names = listed([_check(t) for t in added])
        must = [t for t in tasks if t["mandatory"]]
        what = CASE.get(self.issue.get("case_type", ""), "this problem")
        quoted = next((t["reason"].strip().rstrip(".") for t in added if t.get("reason")), "")
        planned = {CELL.get(t["capability"]) for t in tasks}
        unused = [[cell, why] for cell, why in (("media", "no photo was sent"), ("payment",
                                                                                 "the AI did not ask for it"),
                                                ("promo", "no coupon in this problem")) if cell not in planned]
        if again:
            asked = listed([_check({"capability": a.partition(": ")[0]}) for a in self.sheet.get("follow_ups") or []])
            title = f"One more round: {names}" if added else "The plan stays as it was"
            why = ("The findings did not settle it yet, and this may." if added else
                   f"{words.first_up(asked or 'one more check')} was asked for, but " +
                   (f"code refused it: {refused[0][1]}." if refused else
                    "the AI added none." if part.answered else "no new plan came back."))
            detail = f"The AI adds {names} to the plan." if added else "HiveMind goes on with what it has."
            by, unused = AI, []
        elif plan and plan.get("missing"):
            title, by = "The must-run checks can't all run", ALWAYS
            why, detail, unused = "Without them, HiveMind would be guessing, so a person takes the case.", "", []
        elif part.answered and plan.get("source") == "planner":
            title, by = "An AI plans the checks, and only plans", AI
            detail = f"{number(len(must))} checks always run for {what}. " + (f"The AI adds {names}." if added else
                                                                                  "The AI adds none.")
            why = (f"It added {names}: \u201c{quoted}\u201d." if quoted else f"It added {names} to the {len(must)} "
                                                                             f"must-run checks."
                   if added else f"The {len(must)} must-run checks already cover {what}, so it added none.")
        else:
            title, by = "The must-run checks run on their own", ALWAYS
            why = "No usable plan came from the AI, and these checks never depend on it."
            detail = f"{number(len(must))} checks always run for {what}."
        self.add(["lead"], parts, title, why, detail, by, ai=self.ai("lead", part), unused=unused)
        if part.ended and not part.failed and not (again and not added):
            self.add(["validator"], [], "Code checks the plan before anything runs",
                     "An AI wrote this plan, and an AI can be wrong." if part.answered else "Every plan is checked, "
                                                                                            "the "
                     "must-run checks included.",
                     (f"Accepted: {many(len(tasks), 'check')}, no loops." if not plan.get("missing") else "Not "
                                                                                                          "accepted.")
                     + (f" Refused: {many(len(refused), 'check')} ({refused[0][1]})." if refused else ""),
                     unused=[["ticket", "if a must-run check could not run, a person would take the case"]]
                     if not plan.get("missing") else [], saved="; ".join(f"{a}: {b}" for a, b in refused))

    def _schedule(self, parts: list[PartRun], settled: bool, after: list) -> None:
        """the scheduler runs after every wave; it is a step of its own when it starts a plan, or stops one."""
        part = parts[-1]
        self.stopped_early = self.stopped_early or bool(part.get("plan.stop_condition_met"))
        stopped = next((p.get("plan.stopped") for p in parts if p.get("plan.stopped")), None)
        if stopped:
            self.add(["scheduler"], parts, "The checks stop here",
                     f"The case is {stopped}, and it may not go past its limit.",
                     "The checks that had not started are left out, and a person will look.", saved=str(stopped))
            return
        if self.scheduled or not self.plan:
            return
        self.scheduled = True
        tasks = [t for t in self.plan.get("tasks") or [] if t["capability"] not in self.ran]
        ids = {t["task_id"] for t in tasks}
        wait = [t for t in tasks if set(t["depends_on"]) & ids]
        ready = [t for t in tasks if t not in wait]
        if not ready:
            return
        by_id = {t["task_id"]: t for t in tasks}
        unused, detail = [], ""
        if wait:
            needs = listed([_check(by_id[d]) for d in wait[0]["depends_on"] if d in by_id])
            unused = [[CELL.get(wait[0]["capability"], wait[0]["capability"]), f"has to wait for {needs}"]]
            detail = f"{words.first_up(_check(wait[0]))} waits, because it needs {needs} first."
        self.add(["scheduler"], parts, f"{number(len(ready))} checks can start at once" if len(ready) > 1
                 else "One check can start now",
                 f"These {len(ready)} need nothing from each other. One at a time would only keep the customer waiting."
                 if len(ready) > 1 else "It needs nothing that isn't already known.", detail, unused=unused)

    def _wave(self, parts: list[PartRun], settled: bool, after: list) -> None:
        tasks = {t["task_id"]: t for t in self.plan.get("tasks") or []}
        at, failed, ai, rows = [], [], [], []
        for part in parts:
            check = part.name.removeprefix("check ")
            cell = CELL.get(check, check)
            at.append(cell)
            self.ran.add(check)
            ai += self.ai(cell, part)
            out = part.output()
            if part.ended and out.get("status", "done") != "done":
                failed.append(cell)
            rows += out.get("findings") or []
        self.no_answer += failed
        new = [f for f in map(_finding, rows) if f is not None]
        for f in new:
            if f.type == "order.status":
                self.names.update({line["sku"]: line["name"] for line in f.facts.get("lines", [])})
        self.findings += new
        mine = [t for t in tasks.values() if CELL.get(t["capability"]) in at]
        extra = [t for t in mine if not t["mandatory"]]
        by = (ALWAYS if not extra else AI if len(extra) == len(mine) else
              f"The rules chose {len(mine) - len(extra)}, the AI added {listed([_check(t) for t in extra])}")
        claim = listed([short(x["name"]) for f in self.findings if f.type == "order.claimed_lines"
                        for x in f.facts.get("lines", [])]) or CASE.get(self.issue.get("case_type", ""), "this problem")
        risk = next((f for f in new if f.type == "risk.assessment"), None)
        silent = f" No answer from {listed([NAME.get(c, c) for c in failed])}." if failed else ""
        unused: list = []
        if at == ["risk"]:
            band = {"elevated": "raised"}.get(risk.facts.get("band"), risk.facts.get("band")) if risk else None
            title = "Now the risk check can run"
            before = {d for t in mine for d in t["depends_on"]}
            needed = [what for check, what in (("customer_history", "the past claims"), ("order",
                                                                                         "what this one is worth"))
                      if any(tasks[d]["capability"] == check for d in before if d in tasks)]
            why = (f"It needs {listed(needed)}, and {'both have' if len(needed) > 1 else 'they have'} just arrived. "
                   if needed == ["the past claims"] or len(needed) > 1 else
                   "What it needs has just arrived. ") + "Without it, HiveMind may not pay alone."
            signals = [words.SIGNAL.get(s, s) for s in (risk.facts.get("signals") or [])] if risk else []
            detail = (f"The risk is {band}: {listed(signals) or 'nothing unusual was seen'}. " if band else "") + \
                "The customer is never told about this check. It can bring in a person, but never refuse a claim."
        elif len(at) == 1:
            title = f"One more look: {NAME.get(at[0], at[0])}"
            why = f"The question it answers: {words.ASKS.get(at[0], 'what do the records say?')}"
            detail = "It only reads, and posts what it found on the case board with its proof."
        else:
            title = f"{number(len(at))} parts look at the same moment"
            why = f"Each one answers a different question about {claim}, and none has to wait for another."
            detail = "Each one only reads, and posts what it found on the case board with its proof."
        self.add(at, parts, title, why, detail + silent, by, ai=ai, also=["progress"], unused=unused,
                 asks=[[c, words.ASKS[c]] for c in at if c in words.ASKS] if len(at) > 1 else [],
                 head="Case board", board=self._board())

    def _board(self) -> list[dict]:
        """what the checks found so far, the lines that matter most when there are too many."""
        told = [f.type for f in self.findings]
        rows = []
        for i, f in enumerate(self.findings):
            line = words.finding_line(f, self.names)
            if line and not (f.type == "order.status" and "order.claimed_lines" in told):
                rows.append((line[0], i, _line(line[1], strong=f.type == "risk.assessment")))
        rows += [(9, 1000 + i, _line(f"{NAME.get(c, c)}: no answer", strong=True)) for i,
                 c in enumerate(self.no_answer)]
        kept = sorted(sorted(rows, key=lambda r: (-r[0], r[1]))[:BOARD_LINES], key=lambda r: r[1])
        left = len(rows) - len(kept)
        if left:
            kept = sorted(sorted(kept, key=lambda r: (-r[0], r[1]))[:-1], key=lambda r: r[1])
            return [r[2] for r in kept] + [_line(f"and {left + 1} more")]
        return [r[2] for r in kept]

    def _reconcile(self, parts: list[PartRun], settled: bool, after: list) -> None:
        part, sheet = parts[0], parts[0].output()
        if sheet:
            self.sheet = sheet
        claims = sheet.get("claims") or []
        kind = next((f.facts.get("claim") for f in self.findings if f.type == "order.claimed_lines"), "missing")
        proven = {"damaged": "damaged, proven", "wrong_item": "wrong item, proven"}.get(kind, "missing, proven")
        state = {"corroborated": proven, "contradicted": "the records say otherwise",
                 "uncorroborated": "can't be proven either way"}
        rows = [(short(c["about"]) if c.get("sku") else "The claim",
                 state.get(c["status"], c["status"]) if c.get("sku") or c["status"] != "corroborated" else "proven")
                for c in claims]
        unused = [[CELL.get(t["capability"], t["capability"]), "no longer needed: the findings already agreed"]
                  for t in self.plan.get("tasks") or [] if self.stopped_early and t["capability"] not in self.ran]
        asks = sheet.get("follow_ups") or []
        conflict = next((c.get("why") for c in sheet.get("contradictions") or []), None)
        by = AI if sheet.get("source") == "reconciler" else ALWAYS
        done = len(self.ran)
        if sheet and by == ALWAYS:
            title = "The findings are only listed, not judged"
            why = "No AI answered here, and HiveMind does not guess, so a person will decide."
        elif asks:
            title = "The records disagree" if conflict else "Something is still open"
            check = _check({"capability": asks[0].partition(": ")[0]})
            why = f"{words.first_up(check)} might settle it, so it is asked for."
        elif conflict:
            title, why = "The records disagree", f"{words.first_up(words.conflict(str(conflict))).rstrip('.')}."
        else:
            title = "What do the findings add up to?"
            why = f"{number(done)} checks have answered, but nothing has said yet what the answers add up to."
            if not (sheet.get("gaps") or []):
                unused.append(["lead", "would plan one more round, if something were still open"])
            else:
                unused.append(["lead", "would plan one more round, if another check could settle it. None can"])
        detail = " ".join(f"{name}: {what}." for name, what in rows[:4]) or (
            "No finding settles the claim." if sheet else "")
        board = [x for name, what in rows[:3] for x in (_line(name, strong=True), _line(what))]
        if len(rows) > 3:
            board.append(_line(f"and {len(rows) - 3} more"))
        self.add(["reconciler"], parts, title, why, detail, by, ai=self.ai("reconciler", part), head="Fact sheet",
                 board=board, unused=unused, saved=sheet.get("note") or "")

    # deciding and acting

    def _rules(self, parts: list[PartRun], settled: bool, after: list) -> None:
        answer = parts[0].output()
        if answer:
            self.rules = answer
        rows = answer.get("parts") or []
        board, told = [], []
        for p in rows:
            name = (short(p["name"]) if p.get("name") else
                    "Cancel the order" if self.issue.get("case_type") == "cancellation" else
                    "The payment" if p["part"].startswith(("capture:", "intent:")) else "The claim")
            money = rupees(p.get("max_amount_paise") or 0)
            if p["outcome"] == "remedy" and p.get("requires") == "auto":
                what = (f"goodwill {money}, wallet only" if p["basis"] == "benefit_of_doubt" else
                        f"allowed, {money} goes back" if p["kind"] == "cancel" else f"refund {money}")
            elif p["outcome"] == "nothing_owed":
                name, what = (name, "already refunded") if p["rule"] == "already_refunded" else ("Nothing to do"
                              if self.issue.get("case_type") == "cancellation" else "Nothing is owed", "")
            else:
                what = "a person must decide"
            board += [_line(name, strong=True)] + ([_line(what)] if what else [])
            told.append(f"{name}: {words.rule_reason(p['why'])}")
        codes = list(dict.fromkeys(p["why"] for p in rows))
        reasons = list(dict.fromkeys(words.rule_reason(c) for c in codes))
        items = [short(p["name"]) for p in rows if p.get("name")]
        why = (f"{listed(items)}: {reasons[0]}." if len(reasons) == 1 and items else f"{words.first_up(reasons[0])}."
               if len(reasons) == 1 else f"{'. '.join(told[:3])}." if reasons else "")
        self.add(["rules"], parts, "Code, not AI, decides what is allowed", why,
                 "The same rules are checked again before any money moves. "
                 f"Version: {answer.get('rules_version', '')}.",
                 FOUND, head="What the rules allow", board=board[:BOARD_LINES], saved=", ".join(codes))

    def _route(self, parts: list[PartRun], settled: bool, after: list) -> None:
        part, why = parts[0], parts[0].output() or []
        route = part.get("route")
        if self.routed:  # the same part again, only to record that the case waits for a person
            return
        self.routed = part.ended is not None
        reasons = list(dict.fromkeys(words.route_reason(str(w)) for w in why))
        because = f"{words.first_up(listed(reasons[:3]))}." if reasons else ""
        title, detail, unused, line = {
            "auto": ("HiveMind may settle this one alone", "No second look and no person is needed.",
                     [["reviewer", "only if the risk is raised or the records disagree"],
                      ["ticket", "only if a rule asks for a person"]], "HiveMind may act alone"),
            "review": ("A second AI has to agree first", "Nothing is paid until it has looked.",
                       [["ticket", "only if the second look says no"]], "A second look first"),
            "person": ("So it goes to a person", "The customer is told so in neutral words.",
                       [["reviewer", "a second AI can't overrule this"], ["gateway", "nothing may be paid yet"]],
                       "A person must decide"),
            "nothing_owed": ("There is nothing to pay or change", "The decision is kept with its reason.",
                             [["gateway", "there is nothing to pay"]], "Nothing to do"),
            "already_refunded": ("This was already paid back", "The same part is never paid twice.",
                                 [["gateway", "it would pay the same thing twice"]], "Already refunded"),
        }.get(route or "", ("", "", [], ""))
        self.add(["router"], parts, title, because, detail, FOUND, unused=unused, saved="; ".join(map(str, why)),
                 head="Who may say yes", board=[_line(line, strong=True)] if line else [])

    def _propose(self, parts: list[PartRun], settled: bool, after: list) -> None:
        plan = parts[0].output()
        wallet, source = plan.get("destination") == WALLET, plan.get("source")
        where = "to the HiveMart wallet" if wallet else "back the way it was paid"
        total = rupees(plan.get("total_paise") or 0)
        if plan.get("kind") == "cancel":
            title, why, by = ("Cancel it, and give the money back",
                              "It has not been packed, so all of what was paid goes back.", FOUND)
        else:
            title = f"One payment, {where}"
            said = "in the wallet" if wallet else "back the way they paid"
            why, by = {"asked": (f"The customer asked for it {said}.", WORDS),
                       "default": ("The customer didn't say where, so it goes back the way it was paid.", ALWAYS)}.get(
                source or "", ("Goodwill may only go to the wallet." if wallet else
                               "Money taken by mistake goes back where it came from.", ALWAYS))
        other = ["back the way it was paid", "not what they asked for"] if wallet else ["the wallet",
                                                                                        "they did not ask for it"]
        self.add(["planner"], parts, title, why, f"{many(len(plan.get('parts') or []), 'part')}, {total} in all.", by,
                 head="How to put it right", board=[_line(total, big=True), _line(where)] if plan else [],
                 unused=[other] if source in ("asked", "default") else [], saved=plan.get("rationale_summary") or "")

    def _review(self, parts: list[PartRun], settled: bool, after: list) -> None:
        part, review = parts[0], parts[0].output()
        outcome = review.get("outcome")
        title = {"approved": "The second AI agrees",
                 "revised_then_approved": "The second AI agrees, after one correction",
                 "to_a_person": "The second AI does not agree, so a person decides"}.get(outcome or "", "")
        gate = list(dict.fromkeys(words.route_reason(str(g)) for g in review.get("gate") or []))
        self.add(["reviewer"], parts, title,
                 f"It was asked because {listed(gate)}." if gate else "Risky cases get a second look.",
                 "It saw the facts and the plan, not the first AI's thinking. "
                 f"{many(len(review.get('rounds') or []), 'look')}.",
                 AI, ai=self.ai("reviewer", part), saved=review.get("why") or "", head="Second look",
                 board=[_line("Agreed" if outcome != "to_a_person" else "A person must decide",
                              strong=True)] if outcome else [],
                 unused=[["gateway", "nothing may be paid yet"]] if outcome == "to_a_person" else [])

    def _act(self, parts: list[PartRun], settled: bool, after: list) -> None:
        part, made = parts[0], parts[0].output()
        refused, pending = part.get("action.refused"), part.get("action.pending")
        again = part.get("action.sent_again")
        refund = made.get("refund") if made.get("status") == "CANCELLED" else made
        cancelled = made.get("status") == "CANCELLED"
        amount, wallet = (refund or {}).get("amount_paise"), (refund or {}).get("destination") == "wallet"
        if refused:
            self.add(["gateway"], parts, "The last check says no",
                     "The business's records changed or disagree, so nothing is "
                     "paid.", "A person decides instead.", FOUND, saved=str(refused))
            return
        if pending:
            self.add(["gateway"], parts, "The business did not confirm it",
                     "HiveMind never says it is paid until the business "
                     "confirms it.", "It is sent again under the same key, so it can't be paid twice.", FOUND,
                     saved=str(pending))
            return
        if not made and part.get("action.replayed") is not None:  # a cancellation an earlier run was making
            self.add(["gateway"], parts, "Was this already done?",
                     "An earlier run stopped while it was cancelling, so the "
                     "business is asked what really happened.", "It was cancelled then, and nothing is done twice."
                     if part.get("action.replayed") else "HiveMind did not cancel it.", FOUND)
            return
        replayed = bool(made.get("replayed"))
        title = ("The order is cancelled here, and only here" if cancelled else "The money moves here, and only here")
        if again:
            title = "It is sent again, and confirmed this time"
        board = ([_line(rupees(amount), big=True),
                  _line("to the HiveMart wallet" if wallet else "back the way it was paid")]
                 if amount else [_line("Cancelled", strong=True)] if cancelled else [])
        self.add(["gateway"], parts, title,
                 "Only this part can change an order or move money, and it checks the limits once "
                 "more.", "It was done before, so the first answer is used and nothing is paid again." if replayed else
                 "Each change has its own key, so a retry can never pay twice.",
                 head="Cancelled" if cancelled and not amount
                 else "Paid, once", board=board, pays=bool(amount or cancelled), saved=made.get("refund_id") or "",
                 unused=[["ticket", "if this last check said no, a person would decide"]])

    # a person

    def _ticket(self, parts: list[PartRun], settled: bool, after: list) -> None:
        carried = next((p for p in parts if p.get("ticket.decision")), None)
        if carried is not None:
            self._decided(carried)
            return
        case_id = next((p.get("case_id") for p in parts if p.get("case_id")), None)
        reason = next((p.get("ticket.reason") for p in parts if p.get("ticket.reason")), None)
        kind = next((p.get("reply.kind") for p in parts if p.get("reply.kind")), None)
        ai = self.ai("ticket", *parts)
        summarised = any(p.get("ticket.summary_by") for p in parts)
        if reason is None and kind is None and all(p.ended for p in parts) and not summarised:
            if parts[0].get("case.not_waiting"):
                self.add(["ticket"], parts, "That case was settled meanwhile",
                         "Nobody waits for this answer any more, so the "
                         "message is read like any other.", "", FOUND)
                return
            if case_id and case_id not in self.with_person:
                self.with_person.append(case_id)
            self.asked_customer = False
            self.add(["ticket"], parts, "The answer goes to the person who asked",
                     "A person asked the customer this question, "
                     "so no AI reads the answer.", "It is added to the ticket in the customer's own words.", PERSON)
            return
        if kind and reason is None and settled and parts[0].get("ticket.refused"):
            self.add(["ticket"], parts, "The ticket could not be opened",
                     "The business did not take it, so the customer is "
                     "pointed to the app's help instead.", "", FOUND)
            return
        joined = bool(kind and reason is None and settled and not case_id)
        case_id = case_id or (self.run_case if joined else None)
        if case_id and case_id not in self.with_person:
            self.with_person.append(case_id)
        if joined:
            self.add(["ticket"], parts, "The message joins the ticket a person already has", _handed(kind),
                     "It is added in the customer's own words.", FOUND)
            return
        opened = any(p.get("ticket_id") for p in parts)
        unread = (reason or kind) in ("safety", "legal", "unread")
        self.add(["ticket"], parts, "The whole case file goes to a person", _handed(reason or kind),
                 ("An AI wrote the summary from the case file. " if ai else "Code wrote the summary. ") +
                 ("The customer's own words go with it." if unread else "The facts, the reason and a suggested next "
                                                                        "step are on "
                  "one ticket, so the customer never has to explain it again."),
                 FOUND, ai=ai, head="Ticket", saved=str(reason or kind or ""), done=opened or settled,
                 board=[_line("The customer's words")] + ([] if unread else [_line("What the records show")]) +
                 [_line("A suggested next step")])

    def _decided(self, part: PartRun) -> None:
        """a person's decision, carried back: the decision, the action it allows, and what the customer is told."""
        outcome, case_id = part.get("ticket.outcome"), part.get("case_id")
        done = outcome in ("approved", "cancelled", "rejected", "taken_up")
        self._person_done()
        if done and case_id in self.with_person:
            self.with_person.remove(case_id)
        title, detail = {
            "approved": ("They said yes", "They approved the payment."), "cancelled": ("They said yes",
                                                                                       "They approved cancelling."),
            "rejected": ("They said no", "They gave a reason, and the customer hears it."),
            "taken_up": ("They take it from here", "Nothing is paid from the chat."),
            "asked": ("They ask the customer a question", "Their words go to the chat as they wrote them."),
            "refused": ("They said yes, but the last check said no", "The case goes back to them with the reason."),
        }.get(outcome or "", ("Their decision arrives", ""))
        self.add(["ticket"], [part], title, "The customer never chats with the person. HiveMind carries the decision.",
                 detail,
                 PERSON, head="Decided by a person", board=[_line(title, strong=True)])
        if not part.ended or part.failed:
            return
        if {"refundToSource", "creditWallet", "cancelOrder"} & set(part.tools):
            self.add(["gateway"], [],
                     "The last check says no" if outcome == "refused" else "The approved change is made here",
                     "Even a person's yes goes through the one part that can move money, and the records are checked "
                     "again.",
                     "The approval has its own key, so it can be used only once.", pays=outcome in ("approved",
                                                                                                    "cancelled"),
                     head="Approved by a person" if outcome != "refused" else "Not paid",
                     board=[_line("Cancelled" if outcome == "cancelled" else "Paid, once" if outcome == "approved" else
                                  "Back to the person", strong=True)])
        if outcome != "refused":
            self.asked_customer = outcome == "asked"
            self.add(["comm"], [], "The customer hears it in the same chat",
                     "The customer asked here, so they hear the answer here.",
                     "A fixed sentence carries the decision; no AI writes it.", answers=True)

    # the words back

    def _write(self, parts: list[PartRun], settled: bool, after: list) -> None:
        part, self.spoken = parts[0], True
        source, kind = part.get("reply.source"), part.get("reply.kind")
        if kind in ("nothing_owed", "already_refunded"):
            title = "The customer gets a straight answer"
            why = ("It may only say what the records show." if kind == "nothing_owed" else "It says what was already "
                                                                                           "paid back.")
            self.add(["comm"], parts, title, why, "A ready-made sentence, filled in by code. No AI writes it.")
            return
        failed_words = source == "template" and part.asked
        self.add(["comm"], parts, "The customer gets a straight answer",
                 "It may only say what was really found or paid, so code checks every amount in it first.",
                 "The AI's words did not pass the check, so a ready-made sentence was used." if failed_words else
                 "A ready-made sentence, filled in by code." if source == "template" else
                 "An AI wrote it, and code checked its amounts and promises before it was shown.",
                 FOUND, ai=self.ai("comm", part),
                 unused=[["A ready-made sentence",
                          "used if the AI's words fail the check twice"]] if source == "llm" else [])

    def _fixed(self, parts: list[PartRun], settled: bool, after: list) -> None:
        kind = parts[0].get("reply.kind")
        if kind is None or kind == "waiting_for_person":
            return  # not known yet, or told by the ticket and the answer that follow it
        self.spoken = True
        title, why, detail = _READY.get(kind, _READY["other"])
        self.add(["comm"], parts, title, why, detail)

    def _several(self, parts: list[PartRun], settled: bool, after: list) -> None:
        self.spoken = True
        n = parts[0].get("reply.parts") or 2
        self.add(["comm"], parts, "One reply for everything",
                 f"There were {n} things to answer, and one reply is easier to read than "
                 f"{n}.", "The parts come in the order the customer wrote them, with at most one question at the end.")


# one ready-made reply each: title, why, detail
_PERSON_REPLY = ("The customer is told a person will look", "The customer asked here, so they hear the answer here.",
                 "In neutral words. The risk check is never mentioned.")
_ASK = "One question at a time, with buttons when the choices are known."
_READY = {
    "waiting_for_person": _PERSON_REPLY, "safety": _PERSON_REPLY, "legal": _PERSON_REPLY, "unread": _PERSON_REPLY,
    "already_with_person": ("The customer is told a person still has it", "A person decides this case, not HiveMind.",
                            "What they wrote now is on the ticket too."),
    "answer_passed_on": ("The customer is told it was passed on", "The person who asked has the answer now.",
                         "A ready-made sentence."),
    "ask_order": ("HiveMind asks which order", "Guessing the order could pay for the wrong one.", _ASK),
    "ask_items": ("HiveMind asks which item", "Only the named items can be checked against the store's scans.", _ASK),
    "ask_photo": ("HiveMind asks for a photo", "A photo can prove damage the store's records don't show.",
                  "It is asked for once, and the customer can go on without one."),
    "ask_cancel": ("HiveMind asks before it cancels",
                   "The message did not clearly ask to cancel, and it can't be undone.", _ASK),
    "ask_coupon_code": ("HiveMind asks which coupon", "Each coupon has its own terms.", _ASK),
    "ask_again": ("The same question is asked again", "Without the answer, HiveMind would have to guess.", _ASK),
    "person_asks": ("The person's question is asked here", "A person waits for this answer, so it comes first.",
                    "Their words, unchanged."),
    "how_it_stands": ("The customer is told how it stands", "Everything needed is already on record.",
                      "A ready-made sentence, filled in by code."),
    "case_busy": ("The customer is asked to wait a moment", "Another run is working on the same case.",
                  "A ready-made sentence."),
    "cancelled": ("The customer hears it is cancelled", "It may only say what was really done.",
                  "A ready-made sentence, filled in by code."),
    "pending_system": ("The customer is told it isn't confirmed yet",
                       "HiveMind never says it is paid until the business confirms it.",
                       "The confirmation will come in this chat."),
    "no_orders": ("There is no order to look at", "This customer has no orders yet.", "A ready-made sentence."),
    "out_of_scope": ("The customer is told what HiveMind can help with",
                     "A ready-made reply can't promise anything wrong.", "No AI writes it."),
    "english_only": ("The customer is asked to write in English", "HiveMind can only handle English for now.",
                     "A ready-made reply."),
    "clarify": ("HiveMind asks what went wrong", "Guessing could start the wrong case.", "A ready-made reply."),
    "greeting": ("A short hello back", "There is nothing to look up yet.",
                 "A ready-made reply, so no AI has to write it."),
    "thanks": ("A short thank-you back", "There is nothing left to look up.",
               "A ready-made reply, so no AI has to write it."),
    "dropped": ("The customer is told it was dropped", "They asked to leave it.", "A ready-made reply."),
    "trouble": ("The customer is told HiveMind is having trouble",
                "An honest \u201ctry again\u201d is better than a guess.",
                "Nothing was paid or changed on a guess."),
    "other": ("The customer gets a ready-made answer", "The customer asked here, so they hear the answer here.",
              "No AI writes it."),
}


def _grouped(parts: list[PartRun]) -> list[tuple[str, list[PartRun]]]:
    """the parts in the order they started, with those that are told as one step put together."""
    groups: list[tuple[str, list[PartRun]]] = []
    cleaned = False
    for part in parts:
        last = groups[-1][0] if groups else ""
        if part.name == "input_guard" and cleaned or part.name == "intake_triage":
            kind = "read"
        elif part.name == "triage":
            kind = "read" if last == "read" and not any(p.name == "triage" for p in groups[-1][1]) else "next_problem"
        elif part.name.startswith("check "):
            kind = "wave"
        else:
            kind = _KIND.get(part.name, "")
        cleaned = cleaned or part.name == "input_guard"
        if not kind:
            continue
        if kind == last and kind in ("read", "wave", "ticket", "schedule"):
            groups[-1][1].append(part)
        else:
            groups.append((kind, [part]))
    return groups


_KIND = {"session_identity_verifier": "identity", "input_guard": "guard", "case_manager": "case",
         "order_status": "status",
         "promotions_investigator": "coupon", "policy_knowledge_provider": "policy", "case_lead": "plan",
         "scheduler": "schedule", "evidence_reconciler": "reconcile", "policy_eligibility_engine": "rules",
         "approval_router": "route", "resolution_planner": "propose", "independent_reviewer": "review",
         "action_gateway": "act", "escalation_ticketing": "ticket", "customer_communicator": "write",
         "fixed_reply": "fixed", "reply": "several"}


def _line(text: str, strong: bool = False, big: bool = False) -> dict:
    return {"text": text, "strong": strong, "big": big}


def _finding(row: dict) -> Finding | None:
    try:
        return Finding.model_validate(row)
    except ValidationError:
        return None


def _check(task: dict) -> str:
    name = {"inventory_store": "store", "media": "photo", "customer_history": "history"}.get(
        task["capability"], task["capability"])
    return f"the {name.replace('_', ' ')} check"


def _kinds(found: dict[str, int]) -> str:
    return listed([words.HIDDEN.get(k, (k.lower(), k.lower()))[n > 1] for k, n in found.items()])


def _named(issue: dict) -> str:
    """what the message names, in one line."""
    said = []
    if issue.get("items_mentioned"):
        said.append(f"Named: {listed(issue['items_mentioned'])}.")
    if issue.get("order_id"):
        said.append(f"Order {issue['order_id']}.")
    if issue.get("coupon_code"):
        said.append(f"Coupon {issue['coupon_code']}.")
    if issue.get("claimed_amount_paise"):
        said.append(f"Amount named: {rupees(issue['claimed_amount_paise'])}.")
    if issue.get("photo_ids"):
        said.append(f"{words.first_up(many(len(issue['photo_ids']), 'photo'))} sent.")
    return " ".join(said)


def _read_why(issue: dict, what: str) -> str:
    items = listed(issue.get("items_mentioned") or [])
    where = {"wallet": "the money in the wallet",
             "card_or_bank": "the money back the way they paid"}.get(issue.get("money_to") or "")
    said = f"Their words name {items}" if items else f"Their words are about {what}"
    return f"{said}, and ask for {where}." if where else f"{said}."


def _path(kind: str) -> tuple[str, list]:
    """(why this kind of problem goes the way it does, what that leaves out)."""
    short_path = ["The short path", "only for simple questions, such as \u201cwhere is my order?\u201d"]
    if kind == "where_is_my_order":
        return ("It is a question, not a claim: nothing to prove and nothing to pay.",
                [["lead", "there is nothing to plan"], ["rules", "no money is involved"]])
    if kind == "offers_coupons":
        return ("A coupon has written terms, so it only needs two looks: the order and the terms.",
                [["lead", "there is nothing to plan"]])
    if kind == "cancellation":
        return ("Only one thing matters: has the store started packing? So no checks are planned.",
                [["lead", "there is nothing to investigate"]])
    if kind == "delivery_partner_behaviour":
        return ("How someone behaved is for a person to judge, so it goes to a person.",
                [["lead", "no record could settle it"], ["gateway", "no money comes from a report"]])
    if kind in MINIMUM:
        return {"item_missing_or_wrong": "A missing item needs proof, so it takes the full path.",
                "quality": "A damaged item needs proof, so it takes the full path.",
                "refund": "Money back needs proof that it is owed, so it takes the full path.",
                "payment_failed": "A payment problem needs the payment records, so it takes the full "
                                  "path."}[kind], [short_path]
    return "HiveMind has no way to settle this kind by itself, so a person gets it.", []


def _handed(reason: str | None) -> str:
    return {
        "decided_a_person": "The rules or the approval check said a person must decide.",
        "refused_at_action": "The last check before paying said no.",
        "second_dispute": "The customer disagrees a second time, and only a person may decide again.",
        "money_owed": "The coupon should have given more, and HiveMind may not correct it by itself.",
        "no_path_yet": "HiveMind has no way to settle this kind of problem by itself.",
        "partner_report": "It is about how a delivery partner behaved, and a person has to judge that.",
        "safety": "It is about someone's safety, so it goes straight to a person.",
        "legal": "It is a legal complaint, so it goes straight to a person.",
        "unread": "No free AI model was left today to read the message, so a person reads it.",
    }.get(reason or "", "The evidence was not enough for HiveMind to decide, so a person does.")
