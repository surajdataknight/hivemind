"""the conversation state: what a chat is about, so a message like "why was it late?" or "any update?" is read and
answered about the right order and case.

code keeps it: each reply is stored with the chat's problems, the one talked about last first (at most five), how
each stands and what the customer was told, and the messages hivemind writes later (a person's decision, a refund
settled) update it. intake's model is shown it and answers with a problem's label (P1), which code turns into the
order and the case; it never writes an order id the customer did not write.

the state only says what a message is about. it allows nothing: every refund, credit and cancel goes through the
same ownership check, records, rules and limits, read fresh. a problem flagged for a message that tried to give the
system orders stays flagged. it holds ids, codes, amounts and the order's own line names, no one's sentences. a photo
sent before its problem is clear waits here too.
"""

from dataclasses import dataclass
from typing import Any

from hivemind_agents.contracts import CaseRef, ChatState, Issue, Problem, Reply
from hivemind_agents.wording import rupees

MAX_PROBLEMS = 5
NAMES_ITEMS = ("item_missing_or_wrong", "quality")  # the claims made line by line
WITH_A_PERSON = ("AWAITING_HUMAN", "ESCALATED")


@dataclass(frozen=True)
class Topic:
    """a problem as intake's model is shown it: one already worked, one waiting on our open question, or the case a
    person asks the customer about (its problem is not known when no model could read the message it came from)."""

    label: str
    problem: Problem | None = None
    waiting: Issue | None = None
    asked: str | None = None  # the person's question

    @property
    def order_id(self) -> str | None:
        of = self.waiting or self.problem
        return of.order_id if of else None

    @property
    def worked(self) -> Problem:
        """the problem already worked: what the topic is about when nothing waits on our question."""
        assert self.problem is not None
        return self.problem


# reading the state


def topics(chat: ChatState, waiting: list[Issue], person: dict[str, Any] | None = None) -> list[Topic]:
    """the problems waiting on our question first, then the chat's others, labelled P1, P2 and on. before them the
    case a person asks about, when their question (`person`, its pending record) is open."""
    left = list(chat.problems)
    found: list[tuple[Problem | None, Issue | None]] = []
    asked: dict[int, str] = {}
    if person is not None:
        theirs = by_case(chat, person["case_id"])
        left = [p for p in left if p is not theirs]
        found.append((theirs, None))
        asked[1] = person["question"]
    for issue in waiting:
        same = next((p for p in left if (p.case_type, p.order_id) == (issue.case_type, issue.order_id)), None)
        if same is not None:
            left.remove(same)
        found.append((same, issue))
    found += [(p, None) for p in left]
    return [Topic(f"P{n}", p, w, asked.get(n)) for n, (p, w) in enumerate(found[:MAX_PROBLEMS], start=1)]


def shown(about: list[Topic], question: str | None = None) -> str:
    """the problems as intake's model reads them, one line each. the items a customer named in their own words are
    left out: the earlier turns have them."""
    lines: list[str] = []
    for t in about:
        if t.asked is not None and t.problem is None:
            lines.append(f"- {t.label}: an earlier message of theirs: {_asks(t.asked)}")
            continue
        of = t.waiting or t.worked
        what = [of.case_type.replace("_", " "), f"order {of.order_id}" if of.order_id else "no order named yet"]
        if of.coupon_code:
            what.append(f"coupon {of.coupon_code}")
        if t.waiting is None:
            what += t.worked.items
            how = _asks(t.asked) if t.asked is not None else _stands(t.worked)
        else:
            how = "waiting for the customer's answer" + (f' to "{question}"' if question else "")
            question = None  # it is about the first of them
        lines.append(f"- {t.label}: {', '.join(what)}: {how}")
    return "\n".join(lines)


def _asks(question: str) -> str:
    return f'with a person in customer care, waiting for the customer\'s answer to "{question}"'


def _stands(p: Problem) -> str:
    if p.stands == "answered":
        return f"answered; the customer was told it was {p.late_min} minutes late" if p.late_min else "answered"
    if p.stands == "refunded":
        where = "the customer's wallet" if p.paid_to == "wallet" else "the original payment method"
        return f"{rupees(p.amount_paise or 0)} refunded to {where}"
    return {"cancelled": "the order was cancelled", "nothing_owed": "checked, nothing to put right",
            "already_refunded": "already refunded earlier", "with_a_person": "with a person in customer care, not "
            "decided yet", "refused_by_a_person": "refused by a person in customer care",
            "taken_up": "taken up by a person in customer care", "dropped": "left, as the customer asked",
            "pending": "being put right, not confirmed yet"}[p.stands]


def by_case(chat: ChatState, case_id: str | None) -> Problem | None:
    return next((p for p in chat.problems if case_id and p.case_id == case_id), None)


def _alike(chat: ChatState, issue: Issue) -> list[Problem]:
    """the chat's worked problems of the issue's kind on its order (and its coupon, when it names one)."""
    return [p for p in chat.problems if p.case_id and (p.case_type, p.order_id) == (issue.case_type, issue.order_id)
            and (issue.coupon_code is None or p.coupon_code in (None, issue.coupon_code))]


def linked(chat: ChatState, issue: Issue, claimed: list[str] | None = None) -> Problem | None:
    """the problem of this chat an issue is about: one of the same kind on the same order that claims one of the same
    items, else the one the message was read as following, else the one of that kind talked about last."""
    alike = _alike(chat, issue)
    same_items = next((p for p in alike if set(p.items) & set(claimed or [])), None)
    followed = next((p for p in alike if p.case_id == issue.follows), None)
    return same_items or followed or next(iter(alike), None)


def is_another(chat: ChatState, issue: Issue, claimed: list[str]) -> bool:
    """an item claim on an order this chat has a claim of the same kind on, for other lines only: a new claim, not a
    dispute of the first. read from the lines, whatever the message was read as."""
    before = _alike(chat, issue)
    return (issue.case_type in NAMES_ITEMS and bool(claimed) and bool(before) and all(p.items for p in before)
            and not any(set(p.items) & set(claimed) for p in before))


def flagged(chat: ChatState, issue: Issue) -> str | None:
    """the injection check's label of an earlier message about the same case or the same order."""
    return next((p.injection_suspect for p in chat.problems if p.injection_suspect and (
        (p.case_id and p.case_id == issue.follows) or (p.order_id and p.order_id == issue.order_id))), None)


# questions that wait for each other


def in_turn(questions: list[dict[str, Any]]) -> dict[str, Any] | None:
    """one question at a time: the first is asked now, and each other is kept inside the one before it ("before") and
    asked when that one is answered. a question is {"pending": its record, "chips": its buttons}."""
    held: dict[str, Any] | None = None
    for q in reversed(questions):
        held = {**q, "pending": {**q["pending"], "before": held}} if held else q
    return held


def waiting_questions(held: dict[str, Any] | None) -> list[dict[str, Any]]:
    """the questions `in_turn` put together, the one asked now first."""
    found = []
    while held:
        pending = {k: v for k, v in held["pending"].items() if k != "before"}
        found.append({"pending": pending, "chips": held.get("chips") or []})
        held = held["pending"].get("before")
    return found


def by_a_person(pending: dict[str, Any] | None) -> bool:
    """the open question is one a person in customer care asked."""
    return pending is not None and pending.get("asks") == "info_for_person"


def asked_first(new: dict[str, Any], held: dict[str, Any] | None) -> dict[str, Any]:
    """a person's question, asked before the ones that wait already. one they asked before about the same case is
    replaced by it."""
    others = [q for q in waiting_questions(held) if q["pending"].get("case_id") != new["case_id"]]
    first = in_turn([{"pending": new, "chips": []}] + others)
    assert first is not None  # there is one at least
    return first["pending"]


# writing it


def add(chat: ChatState, new: Problem) -> ChatState:
    """the chat with a problem just talked about put first. a problem it knows already keeps its items, its flag and
    what was told. past the limit the oldest goes, a flagged one last."""
    old = next((p for p in chat.problems if (p.case_id and p.case_id == new.case_id) or (
        p.case_id is None and (p.case_type, p.order_id) == (new.case_type, new.order_id))), None)
    rest = [p for p in chat.problems if p is not old]
    if old is not None:
        new = new.model_copy(update={
            "items": list(dict.fromkeys(old.items + new.items)),
            "wrong_item": new.wrong_item or old.wrong_item, "photo_asked": new.photo_asked or old.photo_asked,
            **{k: getattr(new, k) or getattr(old, k) for k in ("coupon_code", "ticket_id", "late_min", "late_cause",
                                                               "injection_suspect")}})
    problems = [new] + rest
    while len(problems) > MAX_PROBLEMS:
        problems.remove(next((p for p in reversed(problems[1:]) if not p.injection_suspect), problems[-1]))
    return chat.model_copy(update={"problems": problems})


def left(issue: Issue) -> Problem:
    """a problem the customer wanted to leave before it was worked."""
    return Problem(case_type=issue.case_type, order_id=issue.order_id, coupon_code=issue.coupon_code,
                   stands="dropped", injection_suspect=issue.injection_suspect)


def basis_of(parts: list[dict]) -> str | None:
    """why a refund was allowed, when all its parts have the one basis."""
    bases = {p.get("basis") for p in parts}
    return bases.pop() if len(bases) == 1 else None


def paid(made: dict[str, Any], reason: str | None = None) -> dict[str, Any]:
    """how a case stands once its action was made: the business's answer to it, and what (or who) allowed it."""
    if "destination" in made:
        return {"stands": "refunded", "amount_paise": made["amount_paise"], "reason": reason,
                "paid_to": "wallet" if made["destination"] == "wallet" else "source"}
    return {"stands": "cancelled", "amount_paise": (made.get("refund") or {}).get("amount_paise"), "reason": reason}


def worked(chat: ChatState, issue: Issue, claimed: list[str], case: CaseRef, piece: Reply) -> Problem:
    """how a case stands after its part of the reply."""
    old = by_case(chat, case.case_id)
    if piece.kind == "how_it_stands" and old is not None:  # nothing happened to it: it was only talked about
        return old
    made = piece.meta.get("action") or {}
    decision = piece.meta.get("decision") or {}
    facts = piece.meta.get("facts") or {}
    news: dict[str, Any] = {"stands": "answered"}
    if case.state in WITH_A_PERSON or piece.kind == "person_asks":
        news = {"stands": "with_a_person", "ticket_id": case.ticket_id}
    elif piece.kind in ("refunded", "wallet_credited", "cancelled"):
        news = paid(made, basis_of((decision.get("proposal") or {}).get("parts", [])))
    elif piece.kind == "already_refunded":
        news = {"stands": "already_refunded",
                "amount_paise": sum(p["max_amount_paise"] for p in decision.get("parts", []))}
    elif piece.kind == "nothing_owed":
        news = {"stands": "nothing_owed"}
    elif piece.kind in ("pending_system", "case_busy"):
        news = {"stands": "pending"}
    return Problem(case_type=case.case_type, order_id=case.order_id, items=claimed, coupon_code=issue.coupon_code,
                   case_id=case.case_id, late_min=facts.get("late_by_min") or None, late_cause=facts.get("late_cause"),
                   wrong_item=issue.wrong_item, photo_asked=issue.photo_asked,
                   injection_suspect=issue.injection_suspect, **news)


def later(chat: ChatState, case_id: str, news: dict[str, Any]) -> ChatState:
    """the chat after a message hivemind wrote about a case later on: the case's problem, with what is new. a case
    the chat no longer lists is added when the news says what it was about."""
    old = by_case(chat, case_id)
    if old is not None:
        return add(chat, old.model_copy(update={k: v for k, v in news.items() if k not in ("case_type", "order_id")}))
    if news.get("case_type") in (None, "unread") or "stands" not in news:
        return chat
    return add(chat, Problem(case_id=case_id, **news))
