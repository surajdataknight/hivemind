"""fault switches: the business makes one fault on purpose, for fault-injection tests. off unless HM_FAULTS=on.

PUT /_faults sets one, GET /_faults shows it and the calls seen since, DELETE /_faults clears it (none of the three
is in the contract). the fault falls on the call numbered `at`, counted from the switch (0 is the next call):
- busy: answers 503 and does nothing
- no_answer: does nothing and gives no answer
- answer_lost: does the work, then gives no answer
- twice: does the work twice and answers the second time
- down: answers 503 to that call and to every call after it, until cleared

no answer: the call is held `hold_s` seconds, then dropped with NoAnswer. in this process the test client raises it
to the caller; over the network, a hold longer than the caller's timeout looks like a timeout.
"""

import asyncio
import os
import threading
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

PATH = "/_faults"
Kind = Literal["busy", "no_answer", "answer_lost", "twice", "down"]


class NoAnswer(Exception):
    """the business gives no answer to this call, on purpose"""


class FaultRequest(BaseModel):
    kind: Kind
    at: int = Field(0, ge=0, description="the call the fault falls on, counted from now (0 is the next call)")
    hold_s: float = Field(0.0, ge=0, le=60, description="seconds a call with no answer is held before it is dropped")


class FaultState(BaseModel):
    kind: Kind | None
    at: int
    hold_s: float
    calls: list[str]  # method and path of each call since the switch, in the order they came
    hit: str | None  # the call the fault fell on (the first one, when down)


class Switch:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._set(None, 0, 0.0)

    def _set(self, kind: Kind | None, at: int, hold_s: float) -> None:
        self.kind, self.at, self.hold_s = kind, at, hold_s
        self.calls: list[str] = []
        self.hit: str | None = None

    def set(self, request: FaultRequest) -> None:
        with self._lock:
            self._set(request.kind, request.at, request.hold_s)

    def clear(self) -> None:
        with self._lock:
            self._set(None, 0, 0.0)

    def state(self) -> FaultState:
        with self._lock:
            return FaultState(kind=self.kind, at=self.at, hold_s=self.hold_s, calls=list(self.calls), hit=self.hit)

    def take(self, call: str) -> tuple[Kind | None, float]:
        """counts a call; the fault that falls on it, if any, and how long to hold it"""
        with self._lock:
            if self.kind is None:
                return None, 0.0
            n = len(self.calls)
            self.calls.append(call)
            if n == self.at or (self.kind == "down" and n > self.at):
                self.hit = self.hit or call
                return self.kind, self.hold_s
            return None, 0.0


switch = Switch()


def _on() -> None:
    if os.environ.get("HM_FAULTS") != "on":
        raise HTTPException(status_code=404, detail="fault switches are off (HM_FAULTS)")


router = APIRouter(include_in_schema=False)


@router.put(PATH, response_model=FaultState)
def set_fault(body: FaultRequest) -> FaultState:
    _on()
    switch.set(body)
    return switch.state()


@router.get(PATH, response_model=FaultState)
def show_fault() -> FaultState:
    _on()
    return switch.state()


@router.delete(PATH, response_model=FaultState)
def clear_fault() -> FaultState:
    _on()
    state = switch.state()
    switch.clear()
    return state


async def _read_body(receive: Receive) -> bytes:
    chunks: list[bytes] = []
    while True:
        message = await receive()
        if message["type"] != "http.request":
            return b"".join(chunks)
        chunks.append(message.get("body", b""))
        if not message.get("more_body"):
            return b"".join(chunks)


def _replay(body: bytes, receive: Receive) -> Receive:
    """the request's body once more; after it, the real connection (for a disconnect)"""
    sent = False

    async def again() -> Message:
        nonlocal sent
        if sent:
            return await receive()
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    return again


async def _discard(message: Message) -> None:
    pass


class FaultMiddleware:
    def __init__(self, app: ASGIApp, switch: Switch = switch) -> None:
        self.app = app
        self.switch = switch

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] == PATH or self.switch.kind is None:
            await self.app(scope, receive, send)
            return
        kind, hold_s = self.switch.take(f"{scope['method']} {scope['path']}")
        if kind is None:
            await self.app(scope, receive, send)
            return
        if kind in ("busy", "down"):
            problem = {"type": "/problems/unavailable", "title": "the business is unavailable", "status": 503,
                       "instance": scope["path"]}
            await JSONResponse(problem, status_code=503, media_type="application/problem+json")(scope, receive, send)
            return
        if kind == "no_answer":
            await self._drop(scope, hold_s)
        body = await _read_body(receive)
        await self.app(scope, _replay(body, receive), _discard)
        if kind == "answer_lost":
            await self._drop(scope, hold_s)
        await self.app(scope, _replay(body, receive), send)  # twice: the second answer goes back

    @staticmethod
    async def _drop(scope: Scope, hold_s: float) -> None:
        await asyncio.sleep(hold_s)
        raise NoAnswer(f"{scope['method']} {scope['path']}: no answer (fault switch)")
