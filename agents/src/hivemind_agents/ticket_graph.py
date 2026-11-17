"""the paused case (blueprint d3 3.6, c23): a case a person decides waits here, from its ticket to the executive's
decision, and then carries the decision back to the customer.

    hand_over -> wait (interrupt) -> carry -> wait   (the executive asked the customer, or the action was refused)
                                           -> end    (paid, cancelled, rejected, or taken up)

one thread per case (thread id: the case id), checkpointed in postgres (the agent schema): after a restart, or in
another process, the case is picked up where it waited. the state is plain json: ids, the case file, the last event.

the executive's decision reaches it as a business event (`ticket.updated`), read by the relay: `resume`. an approval
is acted on through the action gateway under its own key, with the business checking the records again (s33); a
refusal reopens the ticket. the executive never chats with the customer (record 004): hivemind tells them, in fixed
words, and an executive's question waits for the customer's answer, which goes to the ticket with no model.
"""

import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, TypedDict

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt
from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from hivemind_agents import replies
from hivemind_agents.backend_client import ActionRefused, BackendClient, Http
from hivemind_agents.capabilities import action_gateway, escalation
from hivemind_agents.capabilities.identity import IdentityVerifier
from hivemind_agents.llm import ModelRouter
from hivemind_agents.store import ChatStore
from hivemind_agents.tracing import Tracer, set_output

SETTLES = {"source": "3-5 business days", "wallet": "right away"}


class TicketState(TypedDict, total=False):
    case_id: str
    case_type: str              # a case type, or safety / legal
    order_id: str | None
    conversation_id: str
    customer_id: str
    session_id: str
    person_state: str           # AWAITING_HUMAN or ESCALATED: where the case waits for the person
    reason: str
    case_file: dict
    risk: dict | None
    ticket_id: str | None
    summary_by: str
    event: dict | None          # the business event being carried
    seen: list[str]             # events carried, so one read twice is carried once
    outcome: str | None         # approved, cancelled, rejected, taken_up, asked, refused
    detail: str | None


@dataclass
class TicketContext:
    http: Http
    store: ChatStore
    tracer: Tracer
    verifier: IdentityVerifier
    llm: ModelRouter | None     # none: code writes the summary and the risk explanation
    retry_sleep: Callable[[float], None] = time.sleep
    rng: random.Random = field(default_factory=random.Random)
    lock_for: Callable[[str], threading.Lock] | None = None  # the chat service's lock on a conversation

    def backend(self, state: TicketState) -> BackendClient:
        _, token = self.verifier.mint_case_token(state["customer_id"], state["session_id"], state["conversation_id"])
        return BackendClient(self.http, token, self.tracer)

    def tell(self, state: TicketState, text: str, kind: str, meta: dict | None = None) -> None:
        """a message in the case's chat, written after the customer's last one."""
        event = state.get("event") or {}
        body = {"event_id": event.get("id"), "ticket_id": state.get("ticket_id"), **(meta or {})}
        lock = self.lock_for(state["conversation_id"]) if self.lock_for else None
        if lock:
            lock.acquire()
        try:
            self.store.add_message(state["conversation_id"], "assistant", text, kind, case_id=state["case_id"],
                                   meta=body)
        finally:
            if lock:
                lock.release()


Run = Runtime[TicketContext]


def hand_over_node(state: TicketState, runtime: Run) -> dict:
    """c23: the summary and the risk explanation, then the ticket; the case's chat is kept for the answer."""
    ctx = runtime.context
    with ctx.tracer.capability("escalation_ticketing", uses_llm=ctx.llm is not None) as span:
        span.set_attribute("hivemind.case_id", state["case_id"])
        span.set_attribute("hivemind.ticket.reason", state["reason"])
        ctx.store.link_case(state["case_id"], state["conversation_id"])
        text, by = escalation.summary(state["case_file"], ctx.llm)
        explanation, risk_by = escalation.risk_explanation(state.get("risk"), ctx.llm)
        ticket = escalation.open_ticket(ctx.backend(state), state["case_id"], state["reason"], text,
                                        state["case_file"], explanation, ctx.retry_sleep)
        span.set_attribute("hivemind.ticket_id", ticket["ticket_id"])
        span.set_attribute("hivemind.ticket.summary_by", by)
        span.set_attribute("hivemind.ticket.risk_by", risk_by)
        set_output(span, {"ticket_id": ticket["ticket_id"], "opened": ticket["opened"], "summary": text})
    return {"ticket_id": ticket["ticket_id"], "summary_by": by, "seen": state.get("seen") or [], "outcome": None}


def start(state: TicketState) -> str:
    return "wait" if state.get("ticket_id") else "hand_over"


def wait_node(state: TicketState) -> dict:
    """the case waits here, checkpointed, until the business says the executive decided."""
    event = interrupt({"case_id": state["case_id"], "ticket_id": state["ticket_id"]})
    return {"event": event}


def _record(state: TicketState, decision: dict) -> dict:
    return {"route": "person", "ticket_id": state.get("ticket_id"), "decided_by": decision.get("by"),
            "issue": {"type": state["case_type"], "order_id": state.get("order_id")},
            "person_decision": {k: decision.get(k) for k in ("decision", "way", "reason", "total_paise")}}


def carry_node(state: TicketState, runtime: Run) -> dict:
    ctx, event = runtime.context, state["event"]
    seen = list(state.get("seen") or [])
    if event["id"] in seen:
        return {"outcome": "seen_before"}
    seen.append(event["id"])
    decision = event["data"]
    with ctx.tracer.capability("escalation_ticketing") as span:
        span.set_attribute("hivemind.case_id", state["case_id"])
        span.set_attribute("hivemind.ticket.decision", decision["decision"])
        backend = ctx.backend(state)
        if decision["decision"] == "ask":
            result = _ask(ctx, state, backend, decision)
        elif decision["decision"] == "reject" or decision.get("way") == "none":
            result = _no_money(ctx, state, backend, decision)
        else:
            result = _act(ctx, state, backend, decision)
        span.set_attribute("hivemind.ticket.outcome", result["outcome"])
        set_output(span, result)
    return {**result, "seen": seen}


def _ask(ctx: TicketContext, state: TicketState, backend: BackendClient, decision: dict) -> dict:
    backend.move_case(state["case_id"], "AWAITING_CUSTOMER", "person_asks")
    pending = {"asks": "info_for_person", "case_id": state["case_id"], "ticket_id": state["ticket_id"],
               "back_to": state["person_state"], "question": decision["question"]}
    ctx.tell(state, replies.question_from_person(decision["question"]), "person_asks", {"pending": pending})
    return {"outcome": "asked", "detail": None}


def _no_money(ctx: TicketContext, state: TicketState, backend: BackendClient, decision: dict) -> dict:
    rejected = decision["decision"] == "reject"
    backend.move_case(state["case_id"], "DECIDING", "person_decided")
    action_gateway.keep_outcome(state["case_id"], "rejected_by_person" if rejected else "taken_up_by_person",
                                _record(state, decision), backend, ctx.rng, ctx.retry_sleep)
    backend.move_case(state["case_id"], "RESOLVED", "person_rejected" if rejected else "person_took_it_up")
    if rejected:
        ctx.tell(state, replies.rejected(state["case_type"], state.get("order_id"), decision["reason"]),
                 "person_rejected")
    else:
        ctx.tell(state, replies.taken_up(state["case_type"]), "person_took_it_up")
    backend.ticket_event(state["ticket_id"], {"type": "closed"})
    return {"outcome": "rejected" if rejected else "taken_up", "detail": None}


def _act(ctx: TicketContext, state: TicketState, backend: BackendClient, decision: dict) -> dict:
    """the approved action, under the approval's own key; the business checks the records again (s33)."""
    case_id, approval_id = state["case_id"], decision["approval_id"]
    key = f"{case_id}:approval:{approval_id}"
    backend.move_case(case_id, "ACTIONING", "person_approved")
    body = {"case_id": case_id, "approval_id": approval_id, "decision": _record(state, decision)}
    try:
        if decision["way"] == "cancel":
            made = action_gateway.again(lambda: backend.cancel(body, key), ctx.retry_sleep)
        else:
            body["parts"] = [{"part": p["part"], "amount_paise": p["amount_paise"]} for p in decision["parts"]]
            pay = backend.refund if decision["way"] == "refund_to_source" else backend.wallet_credit
            made = action_gateway.again(lambda: pay(body, key), ctx.retry_sleep)
    except (ActionRefused, action_gateway.StillPending) as exc:
        detail = exc.detail if isinstance(exc, ActionRefused) else "the business did not answer; approve again"
        backend.move_case(case_id, state["person_state"], "refused_at_action")
        backend.ticket_event(state["ticket_id"], {"type": "action_refused", "detail": detail[:500]})
        return {"outcome": "refused", "detail": detail}
    backend.move_case(case_id, "RESOLVED", "person_approved")
    if decision["way"] == "cancel":
        ctx.tell(state, replies.approved_cancel(made["order_id"], made["refund"]), "person_cancelled",
                 {"action": made})
        outcome = "cancelled"
    else:
        ctx.tell(state, replies.approved_refund(made["order_id"], made["amount_paise"], made["destination"],
                                                made["expected_settlement"]),
                 "person_refunded", {"action": made})
        outcome = "approved"
    backend.ticket_event(state["ticket_id"], {"type": "closed"})
    return {"outcome": outcome, "detail": None}


def after_carry(state: TicketState) -> str:
    return END if state["outcome"] in ("approved", "cancelled", "rejected", "taken_up") else "wait"


def build_ticket_graph(checkpointer: PostgresSaver):
    graph = StateGraph(TicketState, context_schema=TicketContext)
    graph.add_node("hand_over", hand_over_node)
    graph.add_node("wait", wait_node)
    graph.add_node("carry", carry_node)
    graph.add_conditional_edges(START, start, ["hand_over", "wait"])
    graph.add_edge("hand_over", "wait")
    graph.add_edge("wait", "carry")
    graph.add_conditional_edges("carry", after_carry, ["wait", END])
    return graph.compile(checkpointer=checkpointer)


def checkpoint_pool(conninfo: str) -> ConnectionPool:
    """connections for the checkpoints, in the agent schema (the saver names its tables without a schema)."""
    return ConnectionPool(make_conninfo(conninfo, options="-c TimeZone=UTC -c search_path=agent"),
                          kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
                          min_size=1, max_size=4, check=ConnectionPool.check_connection, open=True)


class Tickets:
    """the paused cases of one process: start one when its case goes to a person, resume one when the business says
    the executive decided."""

    def __init__(self, ctx: TicketContext, pool: ConnectionPool):
        self.ctx = ctx
        self.pool = pool
        self.saver = PostgresSaver(pool)
        self.saver.setup()
        self.graph = build_ticket_graph(self.saver)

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

    def state(self, case_id: str) -> dict:
        return dict(self.graph.get_state(self.config(case_id)).values)

    def start(self, state: TicketState) -> dict:
        """hands the case over (c23) and leaves it waiting; a case already waiting is left as it is."""
        found = self.waiting(state["case_id"])
        if found is not None:
            return found
        with self.ctx.tracer.run(state["conversation_id"], state["customer_id"], "") as span:
            span.set_attribute("hivemind.case_id", state["case_id"])
            self.graph.invoke({**state, "ticket_id": None, "event": None, "outcome": None},
                              self.config(state["case_id"]), context=self.ctx)
        return self.waiting(state["case_id"]) or {}

    def resume(self, case_id: str, event: dict) -> dict[str, Any] | None:
        """carries the executive's decision; none when the case was not waiting (or no longer is)."""
        if self.waiting(case_id) is None:
            return None
        values = self.state(case_id)
        with self.ctx.tracer.run(values["conversation_id"], values["customer_id"], "") as span:
            span.set_attribute("hivemind.case_id", case_id)
            self.graph.invoke(Command(resume=event), self.config(case_id), context=self.ctx)
        return self.state(case_id)
