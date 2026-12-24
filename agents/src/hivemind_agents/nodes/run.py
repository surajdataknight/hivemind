"""what one run works with, and what more than one step of the graph uses: the chat's state, the photos and words of
the message, the words of an open question."""

import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from langgraph.runtime import Runtime

from hivemind_agents import replies
from hivemind_agents.backend_client import ActionRefused, BackendClient, BackendError
from hivemind_agents.capabilities import case_manager, input_guard, investigators
from hivemind_agents.capabilities.registry import Capability
from hivemind_agents.case_store import CaseStore, LeaseLost
from hivemind_agents.contracts import (CaseRef, ChatState, Chip, Decision, Issue, Plan, Reply, RunState,
                                       photo_list)
from hivemind_agents.llm import ModelRouter
from hivemind_agents.reply_stream import ReplyStream
from hivemind_agents.tracing import Tracer


@dataclass
class RunContext:
    """what one run works with. none of it is kept after the run."""

    backend: BackendClient
    llm: ModelRouter
    vault: input_guard.PiiVault
    tracer: Tracer
    cases: CaseStore
    known: tuple[tuple[str, str], ...] = ()  # the customer's own details the guard hides (input_guard.known_details)
    finder: input_guard.Finder | None = None  # the guard's local models (pii_finder); none: the patterns alone
    out: ReplyStream = field(default_factory=ReplyStream)
    checks: dict[str, Capability] = field(default_factory=lambda: investigators.CHECKS)
    retry_sleep: Callable[[float], None] = time.sleep
    rng: random.Random = field(default_factory=random.Random)
    reviewer: bool = True  # false: a case the router gates for review is acted on alone (an evaluation run)
    again: bool = False  # the message is run again: its first run was cut off (sweep.py)
    message_seq: int | None = None  # the customer's message being answered, once it is kept
    hand_over: Callable[[dict], None] | None = None  # saves a hand-over before its case goes to a person
    # what became of each photo: looked_at, added (to a case a person has), kept (on a case handed to a person now),
    # asked (waits with our question), later (its case is busy), refused (by the business). none: no problem took it
    photos: dict[str, str] = field(default_factory=dict)


Run = Runtime[RunContext]


def case_of(state: RunState) -> CaseRef:
    """the case being worked: there is one in every step from the case manager on."""
    case = state["case"]
    assert case is not None
    return case


def issue_of(state: RunState) -> Issue:
    """the issue being worked: triage took it."""
    issue = state["issue"]
    assert issue is not None
    return issue


def decision_of(state: RunState) -> Decision:
    """what was decided on the case: every step after deciding has it."""
    decision = state["decision"]
    assert decision is not None
    return decision


def plan_of(state: RunState) -> Plan:
    """the case's plan: every step after the planner has it."""
    plan = state["plan"]
    assert plan is not None
    return plan


def piece_of(state: RunState) -> Reply:
    """the case's part of the reply: every way to the close of the case makes one."""
    piece = state["piece"]
    assert piece is not None
    return piece


def pending_of(state: RunState) -> dict[str, Any]:
    """our open question, for the steps taken only when there is one."""
    pending = state["pending"]
    assert pending is not None
    return pending


def chat_of(state: RunState) -> ChatState:
    return state.get("chat") or ChatState()


def photos_of(state: RunState) -> list[str]:
    """the photos sent with the message, then those an earlier one left waiting."""
    return photo_list(state.get("photos") or [], chat_of(state).photos)


def photos_left(state: RunState, ctx: RunContext) -> list[str]:
    """the photos that wait for the customer's next message: no problem was read in this one, or its case is busy."""
    read = state.get("intake")
    if set(ctx.photos.values()) - {"later"} or (read is not None and read.stopped):
        return []
    return [] if not ctx.photos and (state.get("seen") or state.get("ask")) else photos_of(state)


def words_for_ticket(state: RunState, ctx: RunContext, case_id: str, became: str = "added") -> str:
    """what the customer says now, as a ticket keeps it; the photos sent with it go with the case, except one another
    problem of the message has."""
    others = {p for issue in state.get("todo") or [] for p in issue.photo_ids} | set(ctx.photos)
    free = [p for p in photos_of(state) if p not in others]
    try:
        on_case = case_manager.attach(case_id, free, ctx.backend)
    except BackendError:  # the words still go to the person
        on_case = []
    ctx.photos.update(dict.fromkeys(on_case, became))
    kept = len(on_case)
    note = f" ({kept} photo{'s' if kept > 1 else ''} sent with this)" if kept else ""
    return state["guard"].sanitised_text[:2000 - len(note)] + note


def answer_the_person(state: RunState, ctx: RunContext, span, case_id: str, ticket_id: str, back_to: str) -> None:
    """the customer's words as the answer a person waits for: the case and its ticket go back to them. ActionRefused
    when the case no longer waits."""
    ctx.backend.answer_case(case_id, back_to)
    words = words_for_ticket(state, ctx, case_id)
    try:
        ctx.backend.ticket_event(ticket_id, {"type": "customer_answer", "text": words})
    except ActionRefused as exc:  # answered already, in another chat: kept as a follow-up
        span.set_attribute("hivemind.ticket.refused", exc.detail[:200])
        ctx.backend.ticket_event(ticket_id, {"type": "customer_followup", "text": words})


def question_of(pending: dict) -> str:
    """the words of our open question (a question asked before they were kept is worded again)."""
    if pending.get("asks") == "info_for_person":
        return replies.question_from_person(pending["question"])
    if pending.get("question"):
        return pending["question"]
    if pending.get("asks") == "coupon_code":
        return replies.which_coupon(pending["order_id"])
    if pending.get("asks") == "items":
        return replies.which_item(pending["case_type"], pending["order_id"])
    if pending.get("asks") == "photo":
        return replies.ask_photo(pending["case_type"], pending["order_id"])
    return replies.which_order(pending["case_type"])


def then_ask(reply: Reply, held: dict) -> Reply:
    """the reply with a question that still waits after it, and its buttons."""
    return reply.model_copy(update={
        "text": reply.text + replies.PART_BREAK + question_of(held["pending"]),
        "chips": [Chip(**chip) for chip in held.get("chips") or []],
        "meta": {**reply.meta, "pending": held["pending"]}})


def claim_words(issue: Issue) -> dict:
    """what the customer said about the problem itself, the photos they sent, and whether that message tried to give
    the system orders, kept with a question so the answer does not lose it."""
    return {"items_mentioned": issue.items_mentioned, "claimed_amount_paise": issue.claimed_amount_paise,
            "money_to": issue.money_to, "wrong_item": issue.wrong_item, "photo_ids": issue.photo_ids,
            "photo_asked": issue.photo_asked, "injection_suspect": issue.injection_suspect,
            "all_items": issue.all_items, "to_confirm": issue.to_confirm}


def lease_of(ctx: RunContext, case_id: str):
    lease = ctx.cases.leases.get(case_id)
    if lease is None:
        raise LeaseLost(case_id)
    return lease


def decision_meta(state: RunState) -> dict:
    d = decision_of(state)
    meta: dict = {"decision": {"route": d.route, "why": d.why, "rules_version": d.eligibility.get("rules_version"),
                               "parts": [{k: p.get(k) for k in ("part", "outcome", "max_amount_paise", "basis",
                                                                 "requires", "rule", "why")}
                                         for p in d.eligibility.get("parts", [])]}}
    if d.proposal is not None:
        meta["decision"]["proposal"] = d.proposal.model_dump(mode="json")
    if d.review is not None:
        meta["decision"]["review"] = d.review.model_dump(mode="json")
    sheet = state.get("fact_sheet")
    if sheet is not None:
        meta["fact_sheet"] = {"verdict": sheet.verdict}
    return meta
