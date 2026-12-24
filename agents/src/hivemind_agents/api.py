"""the chat service's web api. the chat screen and the scenario panel talk only to this.

    POST /v1/conversations                      start a chat (session token in the Authorization header)
    GET  /v1/conversations/{id}                 the chat so far
    POST /v1/conversations/{id}/photos          send a photo (kept by the business); its id goes with a message
    POST /v1/conversations/{id}/messages        send a message; the reply comes back as server-sent events
    GET  /v1/panel/cases                        the scenario panel: the latest cases (panel key in the header)
    GET  /v1/panel/cases/{case_id}              one case: plan, checks, findings, fact sheets, reads
    GET  /v1/panel/live/{conversation_id}       the live map: what each message of a chat went through, step by step

the panel and the live map show what hivemind found, the risk check included, so a customer's session token never
opens them: they need the panel key (HM_PANEL_KEY in .env); with none set, both are off.

a message is refused with 429 and a wait (Retry-After) when too many are running at once, or when the messages sent
here have used the day's model calls (limits.py); the refusal's detail is in the customer's words.

with a relay given, the service also reads the business's events while it runs (relay.py): an executive's decision
resumes its case, and a settled refund is told in the chat. with a sweep given, it finishes what a run cut off by a
process that died left, at the start and every 30 s (sweep.py). the chat screen looks for those messages itself.
"""

import json
import logging
import queue
import secrets
import threading
from contextlib import asynccontextmanager
from datetime import datetime, UTC
from typing import Annotated, Literal
from collections.abc import Iterator

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from hivemind_agents.backend_client import ActionRefused
from hivemind_agents.capabilities.identity import NotSignedIn
from hivemind_agents.capabilities.input_guard import MAX_MESSAGE_CHARS
from hivemind_agents.chat import Busy, ChatService, NotYours
from hivemind_agents.contracts import MAX_PHOTOS, IntentHint
from hivemind_agents.limits import Limits
from hivemind_agents.live_map import LiveMap
from hivemind_agents.panel import PanelReader
from hivemind_agents.relay import Relay
from hivemind_agents.sweep import Sweep

log = logging.getLogger("hivemind_agents")


class MessageIn(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    client_msg_id: str = Field(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$",
                               description="made by the screen for each send; a repeat gets the first reply again")
    intent: IntentHint | None = Field(default=None, description="set when the customer pressed a button")
    photo_ids: list[Annotated[str, Field(pattern=r"^ATT-[0-9A-F]{12}$")]] = Field(
        default_factory=list, max_length=MAX_PHOTOS,
        description="photos sent first (POST .../photos), going with this message")


class PhotoIn(BaseModel):
    content_type: Literal["image/jpeg", "image/png"]
    data_base64: str = Field(min_length=4, max_length=2_700_000, description="the photo, at most 2 MB before base64")


def sse(event: dict) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"


def create_app(service: ChatService, panel: PanelReader | None = None, panel_key: str | None = None,
               relay: Relay | None = None, sweep: Sweep | None = None, limits: Limits | None = None,
               live: LiveMap | None = None) -> FastAPI:
    limits = limits or Limits()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        stop = threading.Event()
        workers = [threading.Thread(target=part.run, args=(stop,), name=name, daemon=True)
                   for name, part in (("relay", relay), ("sweep", sweep)) if part is not None]
        for worker in workers:
            worker.start()
        yield
        stop.set()
        for worker in workers:
            worker.join(timeout=10)

    app = FastAPI(title="HiveMind chat service", version="0.3.0", lifespan=lifespan)
    started = datetime.now(UTC).isoformat(timespec="seconds")  # what is kept in memory dates from here

    def session_token(authorization: str | None) -> str:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="send the session token as `Authorization: Bearer <token>`")
        return authorization.removeprefix("Bearer ")

    def refuse(exc: Exception) -> HTTPException:
        if isinstance(exc, NotSignedIn):
            return HTTPException(status_code=401, detail=str(exc))
        if isinstance(exc, NotYours):
            return HTTPException(status_code=404, detail="no such conversation")
        if isinstance(exc, Busy):
            return HTTPException(status_code=409, detail="still working on the previous message")
        return HTTPException(status_code=422, detail=str(exc))

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True}

    @app.post("/v1/conversations")
    def start_conversation(authorization: Annotated[str | None, Header()] = None) -> dict:
        try:
            return service.start_conversation(session_token(authorization))
        except NotSignedIn as exc:
            raise refuse(exc) from None

    @app.get("/v1/conversations/{conversation_id}")
    def get_conversation(conversation_id: str, authorization: Annotated[str | None, Header()] = None) -> dict:
        try:
            return service.conversation(session_token(authorization), conversation_id)
        except (NotSignedIn, NotYours) as exc:
            raise refuse(exc) from None

    @app.post("/v1/conversations/{conversation_id}/photos", status_code=201)
    def send_photo(conversation_id: str, body: PhotoIn, authorization: Annotated[str | None, Header()] = None) -> dict:
        try:
            return service.upload_photo(session_token(authorization), conversation_id, body.content_type,
                                        body.data_base64)
        except (NotSignedIn, NotYours) as exc:
            raise refuse(exc) from None
        except ActionRefused as exc:
            raise HTTPException(status_code=422, detail=exc.detail or "not a photo we can take") from None

    @app.post("/v1/conversations/{conversation_id}/messages")
    def send_message(conversation_id: str, body: MessageIn,
                     authorization: Annotated[str | None, Header()] = None) -> StreamingResponse:
        token = session_token(authorization)
        try:
            service.check(token, conversation_id, body.text)
        except (NotSignedIn, NotYours, ValueError) as exc:
            raise refuse(exc) from None
        refusal = limits.admit()
        if refusal is not None:
            raise HTTPException(status_code=429, detail=refusal.detail,
                                headers={"Retry-After": str(refusal.retry_after_s)})

        events: queue.Queue[dict | None] = queue.Queue()

        counted: list[int] = []  # the model calls known when the customer had the reply

        def show(event: dict) -> None:
            if event["type"] == "done":  # the reply is all there, and the place is free for the next message
                counted.append(event.get("llm_calls", 0))  # a repeat of a message already answered made none
                limits.finished(counted[0])
            events.put(event)
            if event["type"] == "done":
                events.put(None)

        def work() -> None:
            # the whole run happens on this one thread, so its trace spans nest properly
            try:
                done = service.handle_message(token, conversation_id, body.text, body.client_msg_id, body.intent,
                                              show, photos=body.photo_ids)
                limits.count(done.get("llm_calls", 0) - counted[0])  # its ticket's words, written after the reply
            except Busy:
                events.put({"type": "error", "code": "busy", "detail": "still working on the previous message"})
            except NotSignedIn as exc:
                events.put({"type": "error", "code": "not_signed_in", "detail": str(exc)})
            except Exception:  # the customer gets a plain line; the cause goes to the server log
                log.exception("chat run failed")
                events.put({"type": "error", "code": "failed", "detail": "something went wrong on our side"})
            finally:
                if not counted:
                    limits.finished(0)
                events.put(None)

        threading.Thread(target=work, name=f"chat-{conversation_id}", daemon=True).start()

        def stream() -> Iterator[str]:
            while (event := events.get()) is not None:
                yield sse(event)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    def check_panel_key(authorization: str | None, what: str, there: bool) -> None:
        if not there or not panel_key:
            raise HTTPException(status_code=503, detail=f"{what} is off: set HM_PANEL_KEY in .env")
        given = authorization.removeprefix("Bearer ") if authorization and authorization.startswith("Bearer ") else ""
        if not secrets.compare_digest(given.encode(), panel_key.encode()):
            raise HTTPException(status_code=401, detail="send the panel key as `Authorization: Bearer <key>`")

    def panel_reader(authorization: str | None) -> PanelReader:
        check_panel_key(authorization, "the scenario panel", panel is not None)
        assert panel is not None
        return panel

    @app.get("/v1/panel/cases")
    def panel_cases(limit: int = 30, authorization: Annotated[str | None, Header()] = None) -> dict:
        return {"cases": panel_reader(authorization).cases(limit)}

    @app.get("/v1/panel/cases/{case_id}")
    def panel_case(case_id: str, authorization: Annotated[str | None, Header()] = None) -> dict:
        found = panel_reader(authorization).case(case_id)
        if found is None:
            raise HTTPException(status_code=404, detail="no such case")
        return found

    @app.get("/v1/panel/running")
    def panel_running(limit: int = 50, authorization: Annotated[str | None, Header()] = None) -> dict:
        """how ordinary chats run: the last answers, the runs going now, the models that are out, and the day's model
        calls against their limit (limits.py)"""
        reader = panel_reader(authorization)
        return {"answers": reader.answers(limit), "going": service.deps.tracer.notes.going(),
                "out": service.deps.llm.out_now(), "models": service.deps.llm.in_turn(), "since": started,
                "calls_today": [limits.calls_today, limits.calls_a_day]}

    @app.get("/v1/panel/live/{conversation_id}")
    def panel_live(conversation_id: str, authorization: Annotated[str | None, Header()] = None) -> dict:
        check_panel_key(authorization, "the live map", live is not None)
        assert live is not None
        if service.deps.store.owner(conversation_id) is None:  # a chat that was erased is gone from here too
            live.forget({conversation_id})
            raise HTTPException(status_code=404, detail="no such conversation")
        return {"stories": live.stories(conversation_id)}

    return app
