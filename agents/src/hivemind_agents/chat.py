"""the chat service: takes one customer message, runs the case graph, stores both sides, and reports events.

events, in order: `progress` (the message is being read, or a check started or finished, in fixed words), `token`
(a checked piece of the reply), `replace` (the reply so far is replaced by this text), then exactly one `done` with the
stored reply. the text in events is for the customer's eyes, with their own personal data put back; what is stored and
traced keeps the tokens.

a ticket the message opened gets a model's words after `done`, when the chat is free again: nobody waits for them.

a message whose run was cut off (its process died) is run again by the sweep (sweep.py, `run_again`), and so is one
case of a message whose kept action the business later refused (`work_case_again`); nobody waits on their events,
and the chat screen finds the reply when it looks for new messages.
"""

import copy
import logging
import threading
from dataclasses import dataclass, field
from typing import cast
from collections.abc import Callable, Set
from uuid import uuid4

from hivemind_agents import conversation, replies
from hivemind_agents.backend_client import BackendClient, BackendError, Http, NotFound
from hivemind_agents.capabilities.identity import IdentityVerifier, NotSignedIn
from hivemind_agents.capabilities.input_guard import MAX_MESSAGE_CHARS, Finder, PiiVault, guard, known_details
from hivemind_agents.capabilities.intake import HISTORY_TURNS, PHOTO_TYPES, photo_sent
from hivemind_agents.case_store import CaseStore
from hivemind_agents.contracts import Chip, IntentHint, Reply, RunState
from hivemind_agents.graph import RECURSION_LIMIT, build_graph
from hivemind_agents.llm import LLMUnavailable, ModelRouter
from hivemind_agents.nodes.run import RunContext, photos_left
from hivemind_agents.nodes.special_cases import NO_TICKET, TO_A_PERSON
from hivemind_agents.store import ChatStore
from hivemind_agents.ticket_graph import Tickets, TicketState
from hivemind_agents.tracing import Tracer, set_output

Emit = Callable[[dict], None]
log = logging.getLogger("hivemind_agents")


class NotYours(Exception):
    """no such conversation for this customer."""


class Busy(Exception):
    """the chat is still working on the previous message."""


@dataclass
class Deps:
    http: Http            # reaches the backend
    llm: ModelRouter
    store: ChatStore
    tracer: Tracer
    verifier: IdentityVerifier
    reviewer: bool = True  # false: gated cases are acted on without the reviewer (an evaluation run)
    tickets: Tickets | None = None  # the paused cases (ticket_graph.py); none: a case for a person gets no ticket
    finder: Finder | None = None  # the guard's local models (pii_finder); none: the patterns alone


@dataclass
class Ran:
    """a message's run once its reply is out: the `done` event, and what its tickets' better words need."""

    done: dict
    conversation_id: str = ""
    llm: ModelRouter | None = None
    opened: list[str] = field(default_factory=list)  # the cases whose ticket the run opened


def _paid(meta: dict) -> list[dict]:
    """the money a reply tells of, as the business confirmed it: how much, for which order, and where to."""
    paid = []
    for made in [meta.get("action")] + [(p.get("meta") or {}).get("action") for p in meta.get("parts") or []]:
        refund = (made or {}).get("refund") if (made or {}).get("status") == "CANCELLED" else made
        if refund and refund.get("amount_paise"):
            paid.append({"order_id": refund["order_id"], "amount_paise": refund["amount_paise"],
                         "to": refund["destination"], "cancelled": refund is not made})
    return paid


class ChatService:
    def __init__(self, deps: Deps):
        self.deps = deps
        self.graph = build_graph()
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        if deps.tickets is not None:  # a message hivemind writes later waits for the customer's turn to finish
            deps.tickets.ctx.lock_for = self.lock_for

    # sign-in and conversations

    def who(self, session_token: str) -> tuple[str, str]:
        return self.deps.verifier.verify_session(session_token)

    def start_conversation(self, session_token: str) -> dict:
        customer_id, session_id = self.who(session_token)
        conversation_id = self.deps.store.create_conversation(customer_id, session_id)
        return self.conversation(session_token, conversation_id)

    def conversation(self, session_token: str, conversation_id: str) -> dict:
        customer_id, _ = self.who(session_token)
        self._check_owner(conversation_id, customer_id)
        vault = self.deps.store.load_vault(conversation_id)
        rows = self.deps.store.messages(conversation_id)
        return {"conversation_id": conversation_id, "messages": [self._shown(row, vault) for row in rows]}

    def _check_owner(self, conversation_id: str, customer_id: str) -> None:
        if self.deps.store.owner(conversation_id) != customer_id:
            raise NotYours(conversation_id)

    @staticmethod
    def _shown(row: dict, vault: PiiVault) -> dict:
        """a stored message as the customer sees it. `paid` and `with_a_person` repeat what its words already say,
        for the screen's receipt and its "with a person" line."""
        meta = row["meta"]
        return {"seq": row["seq"], "role": row["role"], "text": vault.restore(row["text"]), "kind": row["kind"],
                "case_id": row["case_id"], "client_msg_id": row.get("client_msg_id"), "chips": meta.get("chips", []),
                "photo_ids": meta.get("photo_ids", []),
                "paid": _paid(meta), "with_a_person": any(p.get("stands") == "with_a_person" for p in
                                                          (meta.get("state") or {}).get("problems", [])),
                "created_at": row["created_at"].isoformat()}

    # one message

    def check(self, session_token: str, conversation_id: str, text: str) -> None:
        """everything that can refuse a message before any work starts."""
        customer_id, _ = self.who(session_token)
        self._check_owner(conversation_id, customer_id)
        if not text.strip() or len(text) > MAX_MESSAGE_CHARS:
            raise ValueError(f"a message needs 1 to {MAX_MESSAGE_CHARS} characters")

    def handle_message(self, session_token: str, conversation_id: str, text: str, client_msg_id: str,
                       hint: IntentHint | None, emit: Emit, photos: list[str] | None = None) -> dict:
        """runs one message to its reply. returns the `done` event it also emits."""
        self.check(session_token, conversation_id, text)
        lock = self._lock(conversation_id)
        if not lock.acquire(blocking=False):
            raise Busy(conversation_id)
        try:
            ran = self._handle(session_token, conversation_id, text, client_msg_id, hint, emit, photos or [])
        finally:
            lock.release()
        return self._word_tickets(ran)

    def _word_tickets(self, ran: Ran) -> dict:
        """the tickets the run opened, put in better words by a model now that the customer has the reply. the calls
        count with the message's own; whatever goes wrong here, a ticket keeps the words code wrote."""
        if self.deps.tickets is None or ran.llm is None or not ran.opened:
            return ran.done
        before, made = (ran.llm.calls, ran.llm.tokens), []
        for case_id in ran.opened:
            try:
                made += self.deps.tickets.reword(case_id, ran.llm)
            except Exception:  # noqa: BLE001
                log.exception("the ticket of case %s keeps the words code wrote", case_id)
        if ran.llm.calls == before[0]:
            return ran.done
        try:
            self.deps.store.add_calls(ran.conversation_id, ran.done["message"]["seq"], ran.llm.calls - before[0],
                                      ran.llm.tokens - before[1], made)
        except Exception:  # noqa: BLE001
            log.exception("the calls of the tickets of chat %s are not in its saved counts", ran.conversation_id)
        return {**ran.done, "llm_calls": ran.llm.calls, "llm_tokens": ran.llm.tokens}

    def run_again(self, conversation_id: str, seq: int) -> dict | None:
        """runs a customer's message again from the start, when its first run was cut off (its process died) and it
        has no reply; keeps the reply and returns the `done` event. none when the chat is working on a message now,
        or the message has a reply by now. the chat screen finds the reply when it looks for new messages."""
        lock = self._lock(conversation_id)
        if not lock.acquire(blocking=False):
            return None
        try:
            store = self.deps.store
            sent = store.message(conversation_id, seq)
            if sent is None or sent["role"] != "customer":
                return None
            earlier = store.find_submit(conversation_id, sent["client_msg_id"]) if sent["client_msg_id"] else None
            if earlier is not None and earlier[1] is not None:
                return None
            store.mark_run_again(conversation_id, seq)
            customer_id, session_id = store.started_by(conversation_id)
            vault = store.load_vault(conversation_id)
            meta = sent["meta"]
            hint = IntentHint(**meta["hint"]) if meta.get("hint") else None
            ran = self._run(conversation_id, customer_id, session_id, vault, vault.restore(sent["text"]),
                            sent["client_msg_id"], hint, lambda event: None, meta.get("photo_ids", []), kept=seq)
        finally:
            lock.release()
        return self._word_tickets(ran)

    def work_case_again(self, conversation_id: str, seq: int, hint: IntentHint) -> dict:
        """works one case again from the start for the customer's message `seq`, as a button press for it would (no
        model reads the message); the caller holds the chat's lock. keeps the reply and returns the `done` event. the
        message's photos come along only for a problem they are looked at for: the customer heard of them already."""
        store = self.deps.store
        sent = store.message(conversation_id, seq)
        assert sent is not None  # the caller read it from this chat
        customer_id, session_id = store.started_by(conversation_id)
        vault = store.load_vault(conversation_id)
        photos = sent["meta"].get("photo_ids", []) if hint.case_type in PHOTO_TYPES else []
        return self._word_tickets(self._run(conversation_id, customer_id, session_id, vault,
                                            vault.restore(sent["text"]), sent["client_msg_id"], hint,
                                            lambda event: None, photos, kept=seq))

    def upload_photo(self, session_token: str, conversation_id: str, content_type: str, data_base64: str) -> dict:
        """a photo the customer sends: the business keeps it (cleaned to its pixels) and gives its id, which goes
        with the next message. ActionRefused when it is not a photo the business takes."""
        customer_id, session_id = self.who(session_token)
        self._check_owner(conversation_id, customer_id)
        _, case_token = self.deps.verifier.mint_case_token(customer_id, session_id, conversation_id)
        backend = BackendClient(self.deps.http, case_token, self.deps.tracer)
        kept = backend.upload_photo(content_type, data_base64)
        return {"photo_id": kept["attachment_id"], "width": kept["width"], "height": kept["height"]}

    def _lock(self, conversation_id: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks.setdefault(conversation_id, threading.Lock())

    lock_for = _lock

    def _hand_over(self, handovers: list[dict], span, prepared: Set[str] = frozenset()
                   ) -> tuple[dict[str, str], list[str]]:
        """opens the ticket of each case the run handed to a person, outside the run (ticket_graph); (the tickets by
        case, the cases whose ticket could not be opened). `prepared`: the cases whose hand-over the run saved."""
        opened, failed = {}, []
        for handover in handovers:
            if self.deps.tickets is None:
                failed.append(handover["case_id"])
                continue
            try:
                waiting = self.deps.tickets.start(cast(TicketState, handover), prepared=handover["case_id"] in prepared)
                opened[handover["case_id"]] = waiting["ticket_id"]
            except Exception as exc:  # the reply still goes out; the sweep tries the saved hand-over again
                span.set_attribute("hivemind.ticket.error", f"{handover['case_id']}: {type(exc).__name__}: {exc}"[:300])
                failed.append(handover["case_id"])
        return opened, failed

    def _handle(self, session_token: str, conversation_id: str, text: str, client_msg_id: str,
                hint: IntentHint | None, emit: Emit, photos: list[str]) -> Ran:
        store = self.deps.store
        customer_id, session_id = self.who(session_token)
        vault = store.load_vault(conversation_id)

        earlier = store.find_submit(conversation_id, client_msg_id)
        if earlier is not None:  # the same message sent twice: answer with what was already said
            _, reply_row = earlier
            if reply_row is None:
                raise Busy(conversation_id)
            done = {"type": "done", "message": self._shown(reply_row, vault), "repeat": True}
            emit(done)
            return Ran(done)
        return self._run(conversation_id, customer_id, session_id, vault, text, client_msg_id, hint, emit, photos)

    def _run(self, conversation_id: str, customer_id: str, session_id: str, vault: PiiVault, text: str,
             client_msg_id: str | None, hint: IntentHint | None, emit: Emit, photos: list[str],
             kept: int | None = None) -> Ran:
        """one run of the case graph to the reply. `kept`: the customer's message is already kept (its seq), and is
        run again."""
        deps, store = self.deps, self.deps.store
        llm = copy.copy(deps.llm)
        llm.calls = 0
        llm.tokens = 0
        with deps.tracer.run(conversation_id, customer_id, "") as run_span:
            state: RunState = {}
            sent_seq: int | None = kept
            if client_msg_id:
                run_span.set_attribute("hivemind.client_msg_id", client_msg_id)
            if kept is not None:
                run_span.set_attribute("hivemind.run_again_of", kept)

            def keep_customer_message(cleaned) -> int:
                """the customer's message is stored as soon as it is clean, before any model sees it."""
                store.save_vault(conversation_id, vault)
                run_span.set_attribute("input.value", cleaned.sanitised_text)
                return store.add_message(conversation_id, "customer", cleaned.sanitised_text, "message",
                                         client_msg_id=client_msg_id,
                                         meta={"flags": cleaned.flags, "pii_found": cleaned.pii_found,
                                               "photo_ids": photos,
                                               **({"hint": hint.model_dump(mode="json")} if hint else {})})["seq"]

            def show(event: dict) -> None:
                emit({**event, "text": vault.restore(event["text"])})

            cases = CaseStore(store.conninfo, holder=f"{conversation_id}:{uuid4().hex[:12]}")
            prepared: dict[str, dict] = {}  # the hand-overs this run saved, by case
            known: tuple[tuple[str, str], ...] = ()

            tickets = deps.tickets

            def hand_over(handover: dict) -> None:
                assert tickets is not None  # the run gets this only with them
                tickets.prepare(cast(TicketState, handover))
                prepared[handover["case_id"]] = handover

            try:
                with deps.tracer.capability("session_identity_verifier") as span:
                    identity, case_token = deps.verifier.mint_case_token(customer_id, session_id, conversation_id)
                    backend = BackendClient(deps.http, case_token, deps.tracer, ledger=cases.record_evidence)
                    try:
                        # the business must know this customer; otherwise nothing runs
                        known = tuple(known_details(backend.me()))
                    except NotFound:
                        raise NotSignedIn("the business does not know this customer") from None
                    span.set_attribute("hivemind.scopes", identity.scopes)

                asked = store.last_assistant_meta(conversation_id, before=kept)
                state = {"conversation_id": conversation_id, "identity": identity, "raw_text": text, "hint": hint,
                         "photos": list(dict.fromkeys(photos))[:3],
                         "history": store.recent_turns(conversation_id, HISTORY_TURNS, before=kept),
                         "chat": store.chat_state(conversation_id, before=kept),
                         "pending": photo_sent(asked.get("pending"), photos),
                         "pending_chips": asked.get("chips", []) if asked.get("pending") else []}
                context = RunContext(backend=backend, llm=llm, vault=vault, tracer=deps.tracer, cases=cases,
                                     known=known, finder=deps.finder,
                                     reviewer=deps.reviewer, again=kept is not None, message_seq=kept,
                                     hand_over=hand_over if tickets is not None else None)
                for mode, chunk in self.graph.stream(state, {"recursion_limit": RECURSION_LIMIT}, context=context,
                                                     stream_mode=["custom", "values"]):
                    if mode == "custom":
                        show(chunk)
                        continue
                    state = cast(RunState, chunk)
                    if sent_seq is None and "guard" in state:
                        sent_seq = context.message_seq = keep_customer_message(state["guard"])
                reply: Reply = state["reply"]
                waiting = photos_left(state, context)
            except (BackendError, LLMUnavailable) as exc:
                run_span.set_attribute("hivemind.trouble", f"{type(exc).__name__}: {exc}")
                if sent_seq is None:
                    sent_seq = keep_customer_message(guard(text, vault, known, deps.finder))  # every find hidden
                reply = Reply(kind="trouble", text=replies.TROUBLE)
                waiting = list(dict.fromkeys(photos + store.chat_state(conversation_id, before=kept).photos))[:3]
                if photos:
                    reply.text += f" {replies.photo_waits(len(photos))}"
                open_question = state.get("pending")
                # our question still waits for its answer; a person's does until their ticket has it
                if open_question and (conversation.by_a_person(open_question) or not state.get("worked")):
                    reply.chips = [Chip(**chip) for chip in state.get("pending_chips") or []]
                    reply.meta = {"pending": open_question}
                    if open_question.get("asks") == "photo":  # the photo waits with the question it answers
                        waiting = [p for p in waiting if p not in (open_question.get("photo_ids") or [])]
                emit({"type": "replace", "text": reply.text})
            except Exception:
                for case_id in prepared:
                    assert tickets is not None  # they prepared it
                    tickets.let_go(case_id)
                raise
            finally:
                cases.close()  # lets go of every case this run still holds

            for case_id in {p.case_id for p in state.get("pieces", []) if p.case_id} | (
                    {reply.case_id} if reply.case_id else set()):
                store.link_case(case_id, conversation_id)  # what the business says later about it comes here
            handovers = {h["case_id"]: h for h in state.get("handovers", [])} | prepared
            opened, no_ticket = self._hand_over(list(handovers.values()), run_span, set(prepared))
            if no_ticket and reply.kind in NO_TICKET:
                reply = reply.model_copy(update={"text": reply.text.replace(TO_A_PERSON[reply.kind],
                                                                            NO_TICKET[reply.kind])})
            if opened:
                reply.meta = {**reply.meta, "tickets": list(opened.values())}
            if no_ticket:
                reply.meta = {**reply.meta, "no_ticket": no_ticket}
            reply.llm_calls = llm.calls
            meta = {**reply.meta, "reply_to": sent_seq, "llm_calls": llm.calls, "llm_tokens": llm.tokens,
                    "chips": [c.model_dump() for c in reply.chips]}
            if "intake" in state:
                meta["intake"] = state["intake"].model_dump()
            ran = deps.tracer.notes.current()
            if ran:
                meta["ran"] = ran
            chat = before = store.chat_state(conversation_id)
            if kept is not None:  # run again: the customer may have written since
                waiting = list(dict.fromkeys(waiting + [p for p in before.photos if p not in photos]))[:3]
            chat = chat.model_copy(update={"photos": waiting})
            for problem in state.get("worked", []):
                if problem.case_id in opened:
                    problem = problem.model_copy(update={"ticket_id": opened[problem.case_id]})
                chat = conversation.add(chat, problem)
            if chat.problems or chat != before:
                meta["state"] = chat.model_dump(mode="json", exclude_defaults=True)
            stored = store.add_message(conversation_id, "assistant", reply.text, reply.kind, case_id=reply.case_id,
                                       meta=meta)
            run_span.set_attribute("hivemind.reply.kind", reply.kind)
            run_span.set_attribute("hivemind.llm_calls", llm.calls)
            if reply.case_id:
                run_span.set_attribute("hivemind.case_id", reply.case_id)
            set_output(run_span, reply.text)

        done = {"type": "done", "message": self._shown(stored, vault), "repeat": False,
                "case_state": reply.case_state, "llm_calls": llm.calls, "llm_tokens": llm.tokens}
        emit(done)
        return Ran(done, conversation_id, llm, list(opened))
