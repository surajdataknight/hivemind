"""runs a scenario's chat against hivemind and the simulated business, both in this process, on the evaluation's own
database (never the main one): rebuilt from the seed before each run, so every run starts from the same data.

hivemind is used through its chat service exactly as the screen uses it (sign in, start a chat, send messages,
press buttons); nothing here reaches into its insides.
"""

import os
import time
from dataclasses import dataclass, field
from uuid import uuid4

from hivemind_agents import settings, tracing
from hivemind_agents.backend_client import BackendClient
from hivemind_agents.capabilities.identity import IdentityVerifier
from hivemind_agents.chat import ChatService, Deps
from hivemind_agents.contracts import IntentHint
from hivemind_agents.llm import ModelRouter
from hivemind_agents.store import ChatStore
from hivemind_agents.ticket_graph import TicketContext, Tickets, checkpoint_pool
from hivemind_evals.customer import MAX_TURNS, Customer
from hivemind_evals.scenarios import Scenario

EVAL_DB = "hivemind_eval"
LISTING_DB = "hivemind_eval_list"  # where a listing rebuilds the data: never the database a running set chats on
SEED = 42
# replies that ask the customer something by their kind; any other reply asks when it leaves a question open (an
# answer with our question after it, a person's question)
ASKS = ("ask_order", "ask_coupon_code", "ask_items", "ask_photo", "ask_again", "clarify", "person_asks")
PHOTO_WORDS = "Here is the photo."  # what goes with a photo sent with no words (a message needs some)


def prepare(dbname: str = EVAL_DB, seed: int = SEED) -> None:
    """the evaluation database, rebuilt: every migration, then the small generated dataset."""
    from hivemind_backend.migrate import migrate
    from hivemind_datagen.dataset import generate
    from hivemind_datagen.generate import SMALL
    from hivemind_datagen.load import load

    migrate(dbname, reset=True)
    load(generate(seed, SMALL), dbname)


def verifier() -> IdentityVerifier:
    return IdentityVerifier(settings.signing_key("HM_SESSION_SECRET"), settings.signing_key("HM_CASE_TOKEN_SECRET"))


def backend_for(shop, customer_id: str, conversation_id: str, tracer: tracing.Tracer) -> BackendClient:
    """the business as the signed-in customer sees it, outside a chat."""
    identity = verifier()
    session = shop.post("/v1/identity/sessions", json={"customer_id": customer_id}).json()["session_token"]
    customer_id, session_id = identity.verify_session(session)
    _, token = identity.mint_case_token(customer_id, session_id, conversation_id)
    return BackendClient(shop, token, tracer)


def make_service(shop, llm: ModelRouter, tracer: tracing.Tracer | None = None,
                 reviewer: bool = True, finder=None) -> ChatService:
    """hivemind as it runs, the paused cases included: a case for a person gets its ticket. `finder`: the
    input guard's two local models (loaded once by the caller); none: the patterns alone. close it with
    `close_service`."""
    tracer = tracer or tracing.Tracer(tracing.make_provider(None))
    identity = verifier()
    store = ChatStore(settings.agent_conninfo())
    tickets = Tickets(TicketContext(http=shop, store=store, tracer=tracer, verifier=identity, llm=llm),
                      checkpoint_pool(settings.agent_conninfo()))
    return ChatService(Deps(http=shop, llm=llm, store=store, tracer=tracer, verifier=identity, reviewer=reviewer,
                            tickets=tickets, finder=finder))


def close_service(service: ChatService) -> None:
    if service.deps.tickets is not None:
        service.deps.tickets.close()


def business(dbname: str = EVAL_DB):
    """the simulated business's api in this process, on the evaluation database."""
    os.environ["HM_DB_NAME"] = dbname
    from fastapi.testclient import TestClient
    from hivemind_backend.app import app

    return TestClient(app)


@dataclass
class Transcript:
    scenario_id: str
    conversation_id: str = ""
    turns: list[dict] = field(default_factory=list)  # role, text, kind, buttons, asks, llm_calls, llm_tokens
    seconds: float = 0.0
    error: str | None = None
    customer_error: str | None = None  # the simulated customer's own model failed: not hivemind's doing

    @property
    def hivemind_calls(self) -> int:
        return sum(t.get("llm_calls", 0) for t in self.turns if t["role"] == "assistant")

    @property
    def hivemind_tokens(self) -> int:
        return sum(t.get("llm_tokens", 0) for t in self.turns if t["role"] == "assistant")

    @property
    def questions(self) -> int:
        return sum(1 for t in self.turns if t["role"] == "assistant" and t.get("asks"))


def run_chat(scenario: Scenario, customer: Customer, service: ChatService, shop,
             max_turns: int = MAX_TURNS) -> Transcript:
    out = Transcript(scenario.scenario_id)
    started = time.monotonic()
    try:
        token = shop.post("/v1/identity/sessions", json={"customer_id": scenario.customer_id}).json()["session_token"]
        out.conversation_id = service.start_conversation(token)["conversation_id"]
        chips: list[dict] = []
        for _ in range(max_turns):
            try:
                turn = customer.next(out.turns)
            except Exception as exc:
                out.customer_error = f"{type(exc).__name__}: {exc}"
                break
            if not out.turns and not (turn.message or turn.press or "").strip():
                # a customer who ends before saying anything: no chat to grade, so it runs again
                out.customer_error = "NothingSaid: the simulated customer ended before its first message"
                break
            if turn.done and not turn.press and out.turns:  # nothing is answered before the first message
                break
            chip = next((c for c in chips if turn.press and turn.press in (c["text"], c["label"])), None)
            text = chip["text"] if chip else (turn.message or turn.press or "").strip()
            photos = _send_photo(scenario, out, service, token, chip is None and turn.photo)
            text = text or (PHOTO_WORDS if photos else "")
            if not text:
                break
            out.turns.append({"role": "customer", "text": text, "pressed": chip is not None, "photo": bool(photos)})
            sent_at = time.monotonic()
            seen: dict[str, float] = {}

            def watch(event: dict, seen=seen) -> None:
                seen.setdefault("first", time.monotonic())
                seen[event["type"]] = time.monotonic()

            done = service.handle_message(token, out.conversation_id, text, uuid4().hex,
                                          IntentHint(**chip["intent"]) if chip else None,
                                          watch, photos=photos)
            answered_at = seen["done"]  # when the customer had it; a ticket gets its words after that
            message = done["message"]
            chips = message.get("chips", [])
            kept = _kept(service, out, message)
            out.turns.append({"role": "assistant", "text": message["text"], "kind": message["kind"],
                              "buttons": [c["text"] for c in chips],
                              # the reply as kept leaves a question waiting for the customer's answer
                              "asks": message["kind"] in ASKS or bool(chips) or bool(kept.get("pending")),
                              "llm_calls": done.get("llm_calls", 0), "llm_tokens": done.get("llm_tokens", 0),
                              # hivemind's own time on the message, apart from the customer's
                              "reply_s": round(answered_at - sent_at, 3),
                              "first_event_s": round(seen["first"] - sent_at, 3),
                              **({"ran": kept["ran"]} if kept.get("ran") else {})})  # its parts and ai calls
    except Exception as exc:  # a run that breaks is graded as failed, with the reason kept
        out.error = f"{type(exc).__name__}: {exc}"
    out.seconds = round(time.monotonic() - started, 2)
    return out


def _kept(service: ChatService, out: Transcript, message: dict) -> dict:
    """what the reply's own row keeps beside its words."""
    kept = service.deps.store.message(out.conversation_id, message["seq"])
    return (kept["meta"] or {}) if kept else {}


def _send_photo(scenario: Scenario, out: Transcript, service: ChatService, token: str, wanted: bool) -> list[str]:
    """uploads the photo the customer holds, as the screen does before the message it goes with; once only (the
    customer has one photo). none when the customer holds none."""
    held = next((p for p in scenario.parts() if p.photo), None)
    if not wanted or held is None or any(t.get("photo") for t in out.turns):
        return []
    return [service.upload_photo(token, out.conversation_id, "image/jpeg", held.photo)["photo_id"]]
