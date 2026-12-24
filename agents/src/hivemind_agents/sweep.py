"""the sweep: finishes what a run cut off part-way left (its process died), when the service starts and every 30 s.

- a paused case cut off between two saves is carried on from the last one (`Tickets.carry_on`); so is one whose
  ticket would not open, for a day, or whose decision could not be carried out, for a week.
- a customer's message with no reply is run again from the start (`ChatService.run_again`), once at most, when the
  run that kept it is over: kept more than a lease's time ago, and no case held by a run of its chat. a case that run
  left part-way is carried on by the case manager; one cut off while acting acts again under the same key, so the
  business hands back what was already done and nothing is paid twice.
- a message the customer has had an answer to since (other than "already looking into this") is left alone, and so
  is one older than a day.
- an action the business did not confirm (its case waits on the system) is sent again under the same key, one try a
  sweep, for a day (`send_again`): answered, the customer is told what was done, from a template, and the case is
  resolved; refused (the records changed meanwhile), the case is worked again at once for the customer's message, as
  a button press for it would, so the rules decide on the records as they are now; no answer, the case waits on the
  system again and the sweep stops trying others until the next one. any run of the case after the one that kept
  the action takes it over: the sweep leaves it.
- so is an action whose case could not be moved after it (the business went down), its case still acting; one the
  business answered then is not sent again: the case is resolved and the customer told.
- once an hour, the chats kept past their time are deleted (`Retention.forget_quiet_chats`).
"""

import logging
import threading
import time
from datetime import timedelta
from uuid import uuid4

from hivemind_agents import conversation, replies
from hivemind_agents.backend_client import ActionRefused, BackendClient, BackendError
from hivemind_agents.capabilities import action_gateway, communicator
from hivemind_agents.case_store import LEASE_TTL, CaseStore
from hivemind_agents.chat import ChatService
from hivemind_agents.contracts import IntentHint
from hivemind_agents.retention import Retention
from hivemind_agents.tracing import set_output

INTERVAL_S = 30.0
WITHIN = timedelta(days=1)
FORGET_EVERY_S = 3600.0
log = logging.getLogger("hivemind_agents")


class Sweep:
    def __init__(self, service: ChatService, interval_s: float = INTERVAL_S, older_than: timedelta = LEASE_TTL,
                 within: timedelta = WITHIN, retention: Retention | None = None):
        self.service = service
        self.interval_s = interval_s
        self.older_than = older_than
        self.within = within
        self.retention = retention
        self._forgot_at: float | None = None

    def sweep_once(self) -> dict[str, int]:
        """how many paused cases were carried on, messages run again, customers told of an action confirmed, and
        cases worked again after a refusal."""
        done = {"carried_on": 0, "run_again": 0, "told": 0, "worked_again": 0}
        tickets = self.service.deps.tickets
        for case_id in tickets.cut_off() if tickets is not None else []:
            assert tickets is not None
            try:
                done["carried_on"] += tickets.carry_on(case_id)
            except Exception:  # noqa: BLE001 - one case must not stop the others
                log.exception("the sweep could not carry case %s on", case_id)
        for conversation_id, seq in self.service.deps.store.unanswered(self.older_than, self.within):
            try:
                done["run_again"] += self.service.run_again(conversation_id, seq) is not None
            except Exception:  # noqa: BLE001
                log.exception("the sweep could not run message %s of %s again", seq, conversation_id)
        for kept in self.service.deps.store.unconfirmed(self.within):
            try:
                outcome = send_again(self.service, kept)
            except Exception:  # noqa: BLE001
                log.exception("the sweep could not send the action of case %s again", kept["case_id"])
                continue
            if outcome in ("told", "worked_again"):
                done[outcome] += 1
            if outcome == "no_answer":
                break
        return done

    def forget_once(self) -> int:
        """the chats kept past their time, deleted at most once an hour; how many."""
        now = time.monotonic()
        if self.retention is None or (self._forgot_at is not None and now - self._forgot_at < FORGET_EVERY_S):
            return 0
        self._forgot_at = now
        return self.retention.forget_quiet_chats()

    def run(self, stop: threading.Event) -> None:
        """sweeps until stopped."""
        while not stop.is_set():
            try:
                self.sweep_once()
                self.forget_once()
            except Exception:  # noqa: BLE001 - the sweep must outlive a database that does not answer
                log.exception("the sweep failed; trying again in %.0f s", self.interval_s)
            stop.wait(self.interval_s)


def send_again(service: ChatService, kept: dict) -> str:
    """one more try of an action the business did not confirm, under its own key. what became of it: told,
    worked_again (refused, and the case worked again), refused (with no message to work it again for), no_answer,
    taken_over (a run of the case since), or busy (its chat or its case is being worked now)."""
    lock = service.lock_for(kept["conversation_id"])
    if not lock.acquire(blocking=False):
        return "busy"
    try:
        outcome = _try_again(service, kept)
        if outcome == "refused" and kept["message_seq"] is not None:
            issue = kept["body"]["decision"]["issue"]
            hint = IntentHint(case_type=issue["type"], order_id=issue["order_id"],
                              items=issue.get("items_mentioned") or [])
            service.work_case_again(kept["conversation_id"], kept["message_seq"], hint)
            return "worked_again"
        return outcome
    finally:
        lock.release()


def _try_again(service: ChatService, kept: dict) -> str:
    """the try itself, under the case's lease, let go before this returns."""
    deps, case_id, conversation_id = service.deps, kept["case_id"], kept["conversation_id"]
    cases = CaseStore(deps.store.conninfo, holder=f"{conversation_id}:sweep-{uuid4().hex[:8]}")
    try:
        lease = cases.acquire(case_id)
        if lease is None:
            return "busy"
        if lease.fence != kept["fence"] + 1:  # another run held the case since: that run answers the customer
            deps.store.close_unconfirmed(case_id, "taken_over")
            return "taken_over"
        deps.store.unconfirmed_tried(case_id, lease.fence)
        customer_id, session_id = deps.store.started_by(conversation_id)
        _, case_token = deps.verifier.mint_case_token(customer_id, session_id, conversation_id)
        backend = BackendClient(deps.http, case_token, deps.tracer)
        with deps.tracer.run(conversation_id, customer_id, "") as run_span, \
                deps.tracer.capability("action_gateway") as span:
            run_span.set_attribute("hivemind.case_id", case_id)
            span.set_attribute("hivemind.action.sent_again", kept["tries"] + 1)
            made = kept["made"]
            try:
                if made is None:
                    backend.move_case(case_id, "ACTIONING", "sent_again")
                    try:
                        made = action_gateway.send(backend, kept)
                    except ActionRefused as exc:  # not sent again: the case is worked again from the start
                        span.set_attribute("hivemind.action.refused", exc.detail[:200])
                        deps.store.close_unconfirmed(case_id, "refused")
                        _move_quietly(backend, case_id, "PENDING_SYSTEM", "refused_at_action")
                        return "refused"
                    deps.store.unconfirmed_made(case_id, made)
                backend.move_case(case_id, "RESOLVED", "sent_again")
            except BackendError as exc:
                span.set_attribute("hivemind.action.pending", str(exc)[:200])
                if made is None:
                    _move_quietly(backend, case_id, "PENDING_SYSTEM", "no_answer")
                return "no_answer"
            set_output(span, made)
        if kept["operation"] == "cancel":
            kind, done = "cancelled", replies.cancelled(made["order_id"], made["refund"])
        else:
            kind = "wallet_credited" if made["destination"] == "wallet" else "refunded"
            done = communicator.refund_in_words(made, kept["parts"])
        deps.store.tell_confirmed(conversation_id, case_id, replies.confirmed(done), kind,
                                  {"action": made, "decision_record_id": made["decision_record_id"],
                                   "sent_again": True},
                                  conversation.paid(made, conversation.basis_of(kept["parts"] or [])))
        return "told"
    finally:
        cases.close()


def _move_quietly(backend: BackendClient, case_id: str, state: str, reason: str) -> None:
    """a move that may fail: the case then stays acting, and the next sweep or message carries it on."""
    try:
        backend.move_case(case_id, state, reason)
    except BackendError:
        pass
