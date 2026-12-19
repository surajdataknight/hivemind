"""the fault switches: each fault falls on the call it names and does what it says; off unless HM_FAULTS=on, and not
in the contract."""

import json
import time

import pytest
from fastapi.testclient import TestClient

from hivemind_backend import faults
from hivemind_backend.app import app
from hivemind_backend.faults import FaultMiddleware, FaultRequest, NoAnswer, Switch


class Counter:
    """a stand-in business: counts the calls that reach it and sends back their body"""

    def __init__(self):
        self.bodies = []

    async def __call__(self, scope, receive, send):
        message = await receive()
        self.bodies.append(message.get("body", b""))
        body = json.dumps({"n": len(self.bodies)}).encode()
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": body})


@pytest.fixture
def shop():
    counter, switch = Counter(), Switch()
    return counter, switch, TestClient(FaultMiddleware(counter, switch))


def test_no_fault_passes_every_call_and_counts_none(shop):
    counter, switch, client = shop
    assert [client.post("/v1/x", json={"a": i}).json()["n"] for i in range(3)] == [1, 2, 3]
    assert switch.state().calls == []


def test_busy_answers_503_without_the_work(shop):
    counter, switch, client = shop
    switch.set(FaultRequest(kind="busy", at=1))
    assert client.get("/v1/a").status_code == 200
    busy = client.post("/v1/b", json={})
    assert busy.status_code == 503
    assert busy.headers["content-type"] == "application/problem+json"
    assert busy.json()["instance"] == "/v1/b"
    assert client.get("/v1/c").json()["n"] == 2
    state = switch.state()
    assert state.calls == ["GET /v1/a", "POST /v1/b", "GET /v1/c"]
    assert state.hit == "POST /v1/b"


def test_no_answer_does_nothing(shop):
    counter, switch, client = shop
    switch.set(FaultRequest(kind="no_answer"))
    with pytest.raises(NoAnswer):
        client.post("/v1/actions/refunds", json={"amount": 1})
    assert counter.bodies == []
    assert client.get("/v1/a").json()["n"] == 1


def test_answer_lost_does_the_work_once(shop):
    counter, switch, client = shop
    switch.set(FaultRequest(kind="answer_lost"))
    with pytest.raises(NoAnswer):
        client.post("/v1/actions/refunds", json={"amount": 1})
    assert [json.loads(b) for b in counter.bodies] == [{"amount": 1}]


def test_twice_does_the_work_twice_and_answers_the_second_time(shop):
    counter, switch, client = shop
    switch.set(FaultRequest(kind="twice"))
    assert client.post("/v1/actions/refunds", json={"amount": 1}).json() == {"n": 2}
    assert [json.loads(b) for b in counter.bodies] == [{"amount": 1}, {"amount": 1}]


def test_down_from_its_call_until_cleared(shop):
    counter, switch, client = shop
    switch.set(FaultRequest(kind="down", at=1))
    assert [client.get(f"/v1/{i}").status_code for i in range(4)] == [200, 503, 503, 503]
    assert switch.state().hit == "GET /v1/1"
    switch.clear()
    assert client.get("/v1/x").json()["n"] == 2


def test_a_held_call_is_dropped_after_its_hold(shop):
    counter, switch, client = shop
    switch.set(FaultRequest(kind="no_answer", hold_s=0.3))
    start = time.monotonic()
    with pytest.raises(NoAnswer):
        client.get("/v1/a")
    tick = time.get_clock_info("monotonic").resolution  # a sleep may end up to one tick of the clock early
    assert time.monotonic() - start >= 0.3 - tick


@pytest.fixture
def business():
    yield TestClient(app)
    faults.switch.clear()


def test_the_switches_are_off_without_hm_faults(business, monkeypatch):
    monkeypatch.delenv("HM_FAULTS", raising=False)
    assert business.put("/_faults", json={"kind": "busy"}).status_code == 404
    assert faults.switch.kind is None


def test_the_business_takes_a_fault_through_its_switch(business, monkeypatch):
    monkeypatch.setenv("HM_FAULTS", "on")
    assert business.put("/_faults", json={"kind": "busy"}).json()["kind"] == "busy"
    assert business.get("/v1/identity/sign-in-options").status_code == 503  # never reaches the database
    cleared = business.delete("/_faults").json()
    assert cleared["hit"] == "GET /v1/identity/sign-in-options"
    assert business.get("/_faults").json() == {"kind": None, "at": 0, "hold_s": 0.0, "calls": [], "hit": None}


def test_the_switches_are_not_in_the_contract():
    assert not any("fault" in path for path in app.openapi()["paths"])
