"""the paused case: a case a person decides waits here, from its ticket to the executive's
decision, and then carries the decision back to the customer.

    write -> hand_over -> wait (interrupt) -> carry -> wait   (the executive asked the customer, or the action
                                                              was refused)
                                                    -> end    (paid, cancelled, rejected, or taken up)

one thread per case (thread id: the case id), checkpointed in postgres (the agent schema): after a restart, or in
another process, the case is picked up where it waited. the state is plain json: ids, the case file, the last event.
the hand-over is saved before its case goes to a person (`prepare`). its ticket opens with the words code wrote; a
model writes better ones once the customer has the reply (`reword`).
a case cut off between two saves (its process died) is carried on from the last one by the sweep (`carry_on`); so is
a hand-over whose ticket could not be opened, for a day, and a decision that could not be carried out (the business
went down), for a week. carrying it out again does nothing twice: the action has its own key, and the customer is told
once per decision.

the executive's decision reaches it as a business event (`ticket.updated`), read by the relay: `resume`. an approval
is acted on through the action gateway under its own key, with the business checking the records again; a
refusal reopens the ticket. the executive never chats with the customer: hivemind tells them, in fixed
words, and an executive's question waits for the customer's answer, which goes to the ticket with no model.
"""

import random
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, UTC
from typing import Any, cast, TypedDict
from collections.abc import Callable

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt
from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from hivemind_agents import conversation, replies
from hivemind_agents.backend_client import ActionRefused, BackendClient, Http
from hivemind_agents.capabilities import action_gateway, escalation
from hivemind_agents.capabilities.identity import IdentityVerifier
from hivemind_agents.llm import ModelRouter
from hivemind_agents.store import ChatStore
from hivemind_agents.tracing import Tracer, set_output

Pool = ConnectionPool[psycopg.Connection[dict[str, Any]]]  # its rows come as dicts

SETTLES = {"source": "3-5 business days", "wallet": "right away"}
OPEN_FOR = timedelta(days=1)  # how long a hand-over whose ticket would not open is tried again
CARRY_FOR = timedelta(days=7)  # and a decision that could not be carried out: longer, as the person sees it as done
PAY_FOR = timedelta(days=1)  # how long an approved action with no answer is sent again before the person hears of it
DONE = ("approved", "cancelled", "rejected", "taken_up")  # the outcomes that end the case's time with a person


class TicketState(TypedDict, total=False):
    case_id: str
    case_type: str              # a case type, or safety / legal / unread
    order_id: str | None
    conversation_id: str
    customer_id: str
    session_id: str
    person_state: str           # AWAITING_HUMAN or ESCALATED: where the case waits for the person
    reason: str
    case_file: dict
    risk: dict | None
    ticket_id: str              # once its ticket is open
    summary: str
    explanation: str | None
    event: dict | None          # the business event being carried
    since: str                  # when that began
    seen: list[str]             # events carried, so one read twice is carried once
    outcome: str | None         # approved, cancelled, rejected, taken_up, asked, refused
    detail: str | None


@dataclass
class TicketContext:
    http: Http
    store: ChatStore
    tracer: Tracer
    verifier: IdentityVerifier
    llm: ModelRouter | None     # none: the summary and the risk explanation stay as code wrote them
    retry_sleep: Callable[[float], None] = time.sleep
    lock_for: Callable[[str], threading.Lock] | None = None  # the chat service's lock on a conversation

    def backend(self, state: TicketState) -> BackendClient:
        _, token = self.verifier.mint_case_token(state["customer_id"], state["session_id"], state["conversation_id"])
        return BackendClient(self.http, token, self.tracer, sleep=self.retry_sleep)

    def chat_of(self, state: TicketState) -> str:
        return (self.store.chat_of(state["case_id"]) or state)["conversation_id"]

    def tell(self, state: TicketState, text: str, kind: str, news: dict, meta: dict | None = None) -> None:
        """a message in the chat the case was last raised in (the customer may have come back in a new one), written
        after the customer's last one. `news`: how the case stands now, so a later "why?" or "any update?" is
        answered about it (conversation.py)."""
        event = state.get("event") or {}
        body = {"event_id": event.get("id"), "ticket_id": state.get("ticket_id"), **(meta or {})}
        conversation_id = self.chat_of(state)
        lock = self.lock_for(conversation_id) if self.lock_for else None
        if lock:
            lock.acquire()
        try:
            about = {k: state[k] for k in ("case_type", "order_id", "ticket_id") if state.get(k)}
            self.store.tell(conversation_id, state["case_id"], text, kind, body, {**about, **news})
        finally:
            if lock:
                lock.release()


Run = Runtime[TicketContext]


def write_node(state: TicketState, runtime: Run) -> dict:
    """the summary and the risk explanation, from code: the customer waits for the ticket, and for no model
    (`Tickets.reword` asks one once they have the reply)."""
    risk = state.get("risk")
    with runtime.context.tracer.capability("escalation_ticketing") as span:
        span.set_attribute("hivemind.case_id", state["case_id"])
        span.set_attribute("hivemind.ticket.summary_by", "code")
        return {"summary": escalation.code_summary(state["case_file"]),
                "explanation": escalation.code_explanation(risk) if risk is not None else None}


def hand_over_node(state: TicketState, runtime: Run) -> dict:
    """the case with the person (already there: no change), then its ticket; the case's chat is kept for the
    answer."""
    ctx = runtime.context
    with ctx.tracer.capability("escalation_ticketing") as span:
        span.set_attribute("hivemind.case_id", state["case_id"])
        span.set_attribute("hivemind.ticket.reason", state["reason"])
        ctx.store.link_case(state["case_id"], state["conversation_id"])
        backend = ctx.backend(state)
        backend.move_case(state["case_id"], state["person_state"], state["reason"])
        ticket = escalation.open_ticket(backend, state["case_id"], state["reason"], state["summary"],
                                        state["case_file"], state.get("explanation"), ctx.retry_sleep)
        span.set_attribute("hivemind.ticket_id", ticket["ticket_id"])
        set_output(span, {"ticket_id": ticket["ticket_id"], "opened": ticket["opened"], "summary": state["summary"]})
    return {"ticket_id": ticket["ticket_id"], "seen": state.get("seen") or [], "outcome": None}


def start(state: TicketState) -> str:
    return "wait" if state.get("ticket_id") else "write"


def wait_node(state: TicketState) -> dict:
    """the case waits here, checkpointed, until the business says the executive decided."""
    event = interrupt({"case_id": state["case_id"], "ticket_id": state["ticket_id"]})
    return {"event": event, "since": datetime.now(UTC).isoformat()}


def _outcome(decision: dict) -> str:
    if decision["decision"] == "ask":
        return "asked"
    if decision["decision"] == "reject":
        return "rejected"
    return {"none": "taken_up", "cancel": "cancelled"}.get(decision.get("way") or "", "approved")


def _record(state: TicketState, decision: dict) -> dict:
    return {"route": "person", "ticket_id": state.get("ticket_id"), "decided_by": decision.get("by"),
            "issue": {"type": state["case_type"], "order_id": state.get("order_id")},
            "person_decision": {k: decision.get(k) for k in ("decision", "way", "reason", "total_paise")}}


def carry_node(state: TicketState, runtime: Run) -> dict:
    """what the executive decided, carried out and told to the customer. a try that goes wrong part-way raises, and the
    whole step runs again (the sweep): each part of it finds what an earlier try did."""
    ctx, event = runtime.context, state["event"]
    assert event is not None  # the case is resumed with one
    seen = list(state.get("seen") or [])
    if event["id"] in seen:
        return {"outcome": "seen_before"}
    seen.append(event["id"])
    decision = event["data"]
    with ctx.tracer.capability("escalation_ticketing") as span:
        span.set_attribute("hivemind.case_id", state["case_id"])
        span.set_attribute("hivemind.ticket.decision", decision["decision"])
        backend = ctx.backend(state)
        result: dict = {"outcome": _outcome(decision), "detail": None}
        if not ctx.store.told(ctx.chat_of(state), event["id"]):
            if result["outcome"] == "asked":
                _ask(ctx, state, backend, decision)
            elif result["outcome"] in ("rejected", "taken_up"):
                _no_money(ctx, state, backend, decision, event["id"])
            else:
                refused = _act(ctx, state, backend, decision)
                if refused is not None:
                    result = {"outcome": "refused", "detail": refused}
        if result["outcome"] in DONE:
            _to_ticket(backend, state, {"type": "closed"})
        span.set_attribute("hivemind.ticket.outcome", result["outcome"])
        set_output(span, result)
    return {**result, "seen": seen}


def _move(backend: BackendClient, case_id: str, to: str, reason: str) -> None:
    """a move the business refuses was made by an earlier try, which got further."""
    try:
        backend.move_decided_case(case_id, to, reason)
    except ActionRefused:
        pass


def _to_ticket(backend: BackendClient, state: TicketState, event: dict) -> None:
    """an event the ticket refuses it had from an earlier try."""
    try:
        backend.ticket_event(state["ticket_id"], event)
    except ActionRefused:
        pass


def _ask(ctx: TicketContext, state: TicketState, backend: BackendClient, decision: dict) -> None:
    backend.move_case(state["case_id"], "AWAITING_CUSTOMER", "person_asks")
    pending = {"asks": "info_for_person", "case_id": state["case_id"], "ticket_id": state["ticket_id"],
               "back_to": state["person_state"], "question": decision["question"]}
    ctx.tell(state, replies.question_from_person(decision["question"]), "person_asks", {"stands": "with_a_person"},
             {"pending": pending})


def _no_money(ctx: TicketContext, state: TicketState, backend: BackendClient, decision: dict, event_id: str) -> None:
    rejected = decision["decision"] == "reject"
    _move(backend, state["case_id"], "DECIDING", "person_decided")
    # the event picks the key, so another try has the same one and the record is kept once
    action_gateway.keep_outcome(state["case_id"], "rejected_by_person" if rejected else "taken_up_by_person",
                                _record(state, decision), backend, random.Random(event_id), ctx.retry_sleep)
    _move(backend, state["case_id"], "RESOLVED", "person_rejected" if rejected else "person_took_it_up")
    if rejected:
        ctx.tell(state, replies.rejected(state["case_type"], state.get("order_id"), decision["reason"]),
                 "person_rejected", {"stands": "refused_by_a_person", "reason": decision["reason"]})
    else:
        ctx.tell(state, replies.taken_up(state["case_type"]), "person_took_it_up", {"stands": "taken_up"})


def _act(ctx: TicketContext, state: TicketState, backend: BackendClient, decision: dict) -> str | None:
    """the approved action, under the approval's own key; the business checks the records again. why it was refused, if
    it was. with no answer from the business the action may be made already, so the same request goes again later; only
    after a day is the person asked to approve it again."""
    case_id, approval_id = state["case_id"], decision["approval_id"]
    key = f"{case_id}:approval:{approval_id}"
    _move(backend, case_id, "ACTIONING", "person_approved")
    body = {"case_id": case_id, "approval_id": approval_id, "decision": _record(state, decision)}
    try:
        if decision["way"] == "cancel":
            made = action_gateway.again(lambda: backend.cancel(body, key), ctx.retry_sleep)
        else:
            body["parts"] = [{"part": p["part"], "amount_paise": p["amount_paise"]} for p in decision["parts"]]
            pay = backend.refund if decision["way"] == "refund_to_source" else backend.wallet_credit
            made = action_gateway.again(lambda: pay(body, key), ctx.retry_sleep)
    except (ActionRefused, action_gateway.StillPending) as exc:
        if isinstance(exc, action_gateway.StillPending) and _younger(state.get("since"), PAY_FOR):
            raise
        detail = exc.detail if isinstance(exc, ActionRefused) else "the business did not answer; approve again"
        _move(backend, case_id, state["person_state"], "refused_at_action")
        _to_ticket(backend, state, {"type": "action_refused", "detail": detail[:500]})
        return detail
    _move(backend, case_id, "RESOLVED", "person_approved")
    if decision["way"] == "cancel":
        ctx.tell(state, replies.approved_cancel(made["order_id"], made["refund"]), "person_cancelled",
                 conversation.paid(made, "person"), {"action": made})
    else:
        ctx.tell(state, replies.approved_refund(made["order_id"], made["amount_paise"], made["destination"],
                                                made["expected_settlement"]),
                 "person_refunded", conversation.paid(made, "person"), {"action": made})
    return None


def _younger(since: str | None, than: timedelta) -> bool:
    return since is not None and datetime.now(UTC) - datetime.fromisoformat(since) < than


def after_carry(state: TicketState) -> str:
    return END if state["outcome"] in DONE else "wait"


def build_ticket_graph(checkpointer: PostgresSaver):
    graph = StateGraph(TicketState, context_schema=TicketContext)
    graph.add_node("write", write_node)
    graph.add_node("hand_over", hand_over_node)
    graph.add_node("wait", wait_node)
    graph.add_node("carry", carry_node)
    graph.add_conditional_edges(START, start, ["write", "wait"])
    graph.add_edge("write", "hand_over")
    graph.add_edge("hand_over", "wait")
    graph.add_edge("wait", "carry")
    graph.add_conditional_edges("carry", after_carry, ["wait", END])
    return graph.compile(checkpointer=checkpointer)


def checkpoint_pool(conninfo: str) -> Pool:
    """connections for the checkpoints, in the agent schema (the saver names its tables without a schema)."""
    return ConnectionPool(make_conninfo(conninfo, options="-c TimeZone=UTC -c search_path=agent"),
                          kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
                          min_size=1, max_size=4, check=ConnectionPool.check_connection, open=True)


class Tickets:
    """the paused cases of one process: start one when its case goes to a person, resume one when the business says
    the executive decided."""

    def __init__(self, ctx: TicketContext, pool: Pool):
        self.ctx = ctx
        self.pool = pool
        self.saver = PostgresSaver(pool)
        self.saver.setup()
        self.graph = build_ticket_graph(self.saver)
        self._running: dict[str, int] = {}  # the cases with a step running in this process
        self._running_guard = threading.Lock()

    def _begin(self, case_id: str, alone: bool = False) -> bool:
        """marks a step of the case running here; with `alone`, only when none is (false then)."""
        with self._running_guard:
            if alone and self._running.get(case_id):
                return False
            self._running[case_id] = self._running.get(case_id, 0) + 1
            return True

    def _end(self, case_id: str) -> None:
        with self._running_guard:
            self._running[case_id] -= 1
            if not self._running[case_id]:
                del self._running[case_id]

    def close(self) -> None:
        self.pool.close()

    @staticmethod
    def config(case_id: str) -> dict:
        return {"configurable": {"thread_id": case_id}}

    def waiting(self, case_id: str) -> dict | None:
        """what the case waits with (its ticket), or none when it is not waiting."""
        snapshot = self.graph.get_state(self.config(case_id))
        if snapshot.interrupts:
            return snapshot.interrupts[0].value
        return None

    def state(self, case_id: str) -> TicketState:
        return cast(TicketState, dict(self.graph.get_state(self.config(case_id)).values))

    def prepare(self, state: TicketState) -> None:
        """saves the hand-over before its case goes to a person, so the sweep opens its ticket if this process dies
        first. the case is marked running here until `start(prepared=True)` or `let_go`; a case already waiting is
        left as it is."""
        self._begin(state["case_id"])
        if self.waiting(state["case_id"]) is None:
            self.graph.invoke({**state, "ticket_id": None, "event": None, "outcome": None},
                              self.config(state["case_id"]), context=self.ctx, interrupt_before=["write"])

    def let_go(self, case_id: str) -> None:
        """a prepared case whose run went no further: the sweep may take it."""
        self._end(case_id)

    def start(self, state: TicketState, prepared: bool = False) -> dict:
        """hands the case over and leaves it waiting; a case already waiting is left as it is. a prepared
        hand-over goes on from its save."""
        case_id = state["case_id"]
        if not prepared:
            self._begin(case_id)
        try:
            found = self.waiting(case_id)
            if found is not None:
                return found
            with self.ctx.tracer.run(state["conversation_id"], state["customer_id"], "") as span:
                span.set_attribute("hivemind.case_id", case_id)
                if prepared and self.graph.get_state(self.config(case_id)).next:
                    self.graph.invoke(None, self.config(case_id), context=self.ctx)
                else:
                    self.graph.invoke({**state, "ticket_id": None, "event": None, "outcome": None},
                                      self.config(case_id), context=self.ctx)
        finally:
            self._end(case_id)
        return self.waiting(case_id) or {}

    def reword(self, case_id: str, llm: ModelRouter | None) -> list[dict]:
        """the open ticket's summary and risk explanation in a model's words instead of code's, for the person who
        decides. asked when nobody waits: whatever goes wrong, the ticket keeps the words it has. returns the notes of
        the calls it made (`llm` counts them)."""
        values = self.state(case_id)
        if llm is None or not values.get("ticket_id") or not escalation.for_a_model(values["case_file"]):
            return []
        with self.ctx.tracer.run(values["conversation_id"], values["customer_id"], "") as run_span:
            run_span.set_attribute("hivemind.case_id", case_id)
            run_span.set_attribute("hivemind.ticket.rewords", True)
            with self.ctx.tracer.capability("escalation_ticketing", uses_llm=True) as span:
                span.set_attribute("hivemind.case_id", case_id)
                risk = values.get("risk")
                text = escalation.summary(values["case_file"], llm)
                explanation = escalation.risk_explanation(risk, llm) if risk is not None else None
                span.set_attribute("hivemind.ticket.summary_by", "model" if text else "code")
                if text or explanation:
                    try:
                        self.ctx.backend(values).reword_ticket(values["ticket_id"], {
                            "instead_of": values["summary"], "summary": text or values["summary"],
                            "risk_explanation": explanation})
                    except ActionRefused as exc:  # decided, or handed over again, meanwhile
                        span.set_attribute("hivemind.ticket.refused", exc.detail[:200])
            return (self.ctx.tracer.notes.current() or {}).get("calls", [])

    def resume(self, case_id: str, event: dict) -> TicketState | None:
        """carries the executive's decision; none when the case was not waiting (or no longer is)."""
        if self.waiting(case_id) is None:
            return None
        values = self.state(case_id)
        self._begin(case_id)
        try:
            with self.ctx.tracer.run(values["conversation_id"], values["customer_id"], "") as span:
                span.set_attribute("hivemind.case_id", case_id)
                self.graph.invoke(Command(resume=event), self.config(case_id), context=self.ctx)
        finally:
            self._end(case_id)
        return self.state(case_id)

    def unfinished(self, case_id: str) -> bool:
        """whether the case's ticket path has steps left: it waits on a person, or a run of it was cut off."""
        return bool(self.graph.get_state(self.config(case_id)).next)

    def cut_off(self) -> list[str]:
        """the cases whose last run stopped between two saves with no error (its process died there), the hand-overs
        saved in the last day whose ticket could not be opened, and the decisions of the last week not carried out."""
        with self.pool.connection() as conn:
            threads = [r["thread_id"] for r in conn.execute("select distinct thread_id from checkpoints")]
        return [case_id for case_id in threads if self._is_cut_off(case_id)]

    def _is_cut_off(self, case_id: str) -> bool:
        snapshot = self.graph.get_state(self.config(case_id))
        if not snapshot.next or snapshot.interrupts:
            return False
        if not any(t.error for t in snapshot.tasks):
            return True
        return _younger(snapshot.created_at, CARRY_FOR if snapshot.next[0] == "carry" else OPEN_FOR)

    def carry_on(self, case_id: str) -> bool:
        """carries a cut-off case on from its last save: the step it was in runs again (a ticket is opened once per
        case, an approved action goes under its own key). false when a step of it is running here now, or it is no
        longer cut off."""
        if not self._begin(case_id, alone=True):
            return False
        try:
            if not self._is_cut_off(case_id):
                return False
            values = self.state(case_id)
            with self.ctx.tracer.run(values["conversation_id"], values["customer_id"], "") as span:
                span.set_attribute("hivemind.case_id", case_id)
                span.set_attribute("hivemind.ticket.carried_on", True)
                self.graph.invoke(None, self.config(case_id), context=self.ctx)
        finally:
            self._end(case_id)
        if not values.get("ticket_id"):  # its ticket was opened just now
            self.reword(case_id, self.ctx.llm)
        return True
