"""the doorway to the business when a call fails: which calls are tried again, how often and for how long; and, in
whole chats on the real backend and the test database, what one failed call does to the customer's message."""

import httpx
import pytest

from hivemind_agents import backend_client, replies
from hivemind_agents.backend_client import (CALL_S, REPEAT_S, WAITS, ActionRefused, BackendClient, BackendError,
                                            NotFound)
from scripted import NO_EXTRA_CHECKS, careful_sheet, draft, issue

ORDER = "ORD-100001"


class Shop:
    """a business that gives these answers in turn (an http status, or an error), each after `takes` seconds."""

    def __init__(self, *answers, takes: float = 0.0):
        self.answers, self.takes = list(answers), takes
        self.now, self.sent = 0.0, 0
        self.waits: list[float] = []

    def request(self, method, url, **kwargs):
        self.sent += 1
        self.now += self.takes
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer, json={"detail": "what the business says"})

    def sleep(self, seconds):
        self.waits.append(seconds)
        self.now += seconds

    def client(self, tracer) -> BackendClient:
        return BackendClient(self, "token", tracer, sleep=self.sleep, clock=lambda: self.now)


SAFE = {
    "who the customer is": lambda c: c.me(),
    "their orders": lambda c: c.my_orders(),
    "an order": lambda c: c.order(ORDER),
    "a trip": lambda c: c.trip(ORDER),
    "stock events": lambda c: c.stock_events("DS-1", "SKU-1", "2026-11-01", "2026-11-02"),
    "the support profile": lambda c: c.support_profile(),
    "policy text": lambda c: c.policy_sections("quality"),
    "a photo": lambda c: c.photo("AT-1"),
    "opening a case": lambda c: c.open_case("quality", ORDER),
    "moving a case": lambda c: c.move_case("CASE-1", "DECIDING"),
    "the rules": lambda c: c.eligibility("CASE-1", {}),
}
ONCE = {
    "a refund": lambda c: c.refund({}, "CASE-1:remedy:1"),
    "a wallet credit": lambda c: c.wallet_credit({}, "CASE-1:remedy:1"),
    "a cancellation": lambda c: c.cancel({}, "CASE-1:cancel"),
    "an outcome": lambda c: c.record_outcome({}, "CASE-1:outcome:1"),
    "a ticket": lambda c: c.open_ticket({}),
    "a ticket's event": lambda c: c.ticket_event("TK-1", {}),
    "a photo sent": lambda c: c.upload_photo("image/jpeg", "abcd"),
    "a photo for a case": lambda c: c.attach_photos("CASE-1", ["AT-1"]),
    "the business's events": lambda c: c.events(0),
}


@pytest.mark.parametrize("failure", [httpx.ConnectError("refused"), httpx.ReadTimeout("no answer"), 500, 503],
                         ids=["refused", "no answer", "500", "503"])
@pytest.mark.parametrize("call", SAFE)
def test_a_call_that_is_safe_to_repeat_is_tried_again(tracer, call, failure):
    shop = Shop(failure, 200)
    SAFE[call](shop.client(tracer))
    assert (shop.sent, shop.waits) == (2, [WAITS[0]])


@pytest.mark.parametrize("failure", [httpx.ReadTimeout("no answer"), 503], ids=["no answer", "503"])
@pytest.mark.parametrize("call", ONCE)
def test_every_other_call_goes_once(tracer, call, failure):
    shop = Shop(failure, 200)
    with pytest.raises(BackendError):
        ONCE[call](shop.client(tracer))
    assert (shop.sent, shop.waits) == (1, [])


def test_three_tries_in_all_then_the_call_has_failed(tracer):
    shop = Shop(503, httpx.ConnectError("refused"), 500, 200)
    with pytest.raises(BackendError, match="getMe: http 500"):
        shop.client(tracer).me()
    assert (shop.sent, shop.waits) == (3, list(WAITS))


def test_the_last_failure_is_the_one_told(tracer):
    shop = Shop(503, 503, httpx.ConnectError("refused"))
    with pytest.raises(BackendError, match="getMe: ConnectError"):
        shop.client(tracer).me()


def test_no_try_that_could_end_past_the_limit(tracer):
    shop = Shop(*[httpx.ReadTimeout("no answer")] * 3, takes=CALL_S)
    with pytest.raises(BackendError, match="ReadTimeout"):
        shop.client(tracer).me()
    assert (shop.sent, shop.waits) == (2, [WAITS[0]])
    assert shop.now <= REPEAT_S < shop.now + WAITS[1] + CALL_S


def test_a_call_that_hangs_once_still_gets_its_answer(tracer):
    shop = Shop(httpx.ReadTimeout("no answer"), 200, takes=CALL_S)
    shop.client(tracer).me()
    assert shop.sent == 2 and shop.now <= REPEAT_S


@pytest.mark.parametrize("status", [400, 401, 403, 409, 422])
def test_an_answer_about_the_request_is_not_asked_again(tracer, status):
    shop = Shop(status, 200)
    with pytest.raises(BackendError, match=f"http {status}"):
        shop.client(tracer).move_case("CASE-1", "DECIDING")
    assert (shop.sent, shop.waits) == (1, [])


def test_nothing_found_is_an_answer(tracer):
    shop = Shop(404, 200)
    with pytest.raises(NotFound):
        shop.client(tracer).order(ORDER)
    assert shop.sent == 1


def test_a_refused_action_is_not_asked_again(tracer):
    shop = Shop(409, 200)
    with pytest.raises(ActionRefused):
        shop.client(tracer).refund({}, "CASE-1:remedy:1")
    assert shop.sent == 1


def test_a_checks_calls_go_once_since_the_whole_check_is_tried_again(tracer):
    shop = Shop(503, 200)
    with pytest.raises(BackendError):
        shop.client(tracer).for_case("CASE-1").order(ORDER)
    assert (shop.sent, shop.waits) == (1, [])


def test_the_trace_says_how_many_tries_a_call_took(tracer, spans):
    shop = Shop(503, 200, 200)
    client = shop.client(tracer)
    client.me()
    client.me()
    tries = [s.attributes.get("hivemind.backend.tries") for s in spans.get_finished_spans()]
    assert tries == [2, None]


# whole chats


class Cut:
    """the backend, but the first `times` calls that `picked` names get no answer: they never left, or (lost) the
    business did them."""

    def __init__(self, inner, picked, times: int = 1, lost: bool = False):
        self.inner, self.picked, self.times, self.lost = inner, picked, times, lost

    def request(self, method, url, **kwargs):
        if self.times > 0 and self.picked(method, url, kwargs.get("json") or {}):
            self.times -= 1
            if self.lost:
                self.inner.request(method, url, **kwargs)
            raise httpx.ReadTimeout("no answer")
        return self.inner.request(method, url, **kwargs)


def to(state):
    return lambda method, url, body: url.endswith("/state") and body["state"] == state


def opening(method, url, body):
    return (method, url) == ("POST", "/v1/cases")


STEPS = {
    "who the customer is": lambda method, url, body: url == "/v1/me",
    "their orders": lambda method, url, body: url == "/v1/me/orders",
    "opening the case": opening,
    "to INVESTIGATING": to("INVESTIGATING"),
    "to DECIDING": to("DECIDING"),
    "the rules": lambda method, url, body: url.endswith("/eligibility"),
    "to ACTIONING": to("ACTIONING"),
    "to RESOLVED": to("RESOLVED"),
}


@pytest.fixture
def no_waits(monkeypatch):
    monkeypatch.setattr(backend_client, "WAITS", (0.0, 0.0))


def claim(chat, data, model):
    fault = data.fault("missing_item", "store_miss")
    model.intakes += [draft(issues=[issue("item_missing_or_wrong", order_id=fault["order_id"], items=["coriander"])],
                            sentiment="negative"), NO_EXTRA_CHECKS]
    model.reconciles.append(careful_sheet)
    return chat.say(f"The coriander was missing from my order {fault['order_id']}.")


def paid(rows):
    return rows("select refund_id from refunds_wallet.refunds where idempotency_key is not null")


@pytest.mark.db
@pytest.mark.parametrize("lost", [False, True], ids=["never left", "answer lost"])
@pytest.mark.parametrize("step", STEPS)
def test_one_failed_call_does_not_end_the_message(chat_as, data, model, cases, rows, service, backend_http, no_waits,
                                                  step, lost):
    chat = chat_as(data.fault("missing_item", "store_miss")["customer_id"])
    service.deps.http = cut = Cut(backend_http, STEPS[step], lost=lost)
    done = claim(chat, data, model)
    assert cut.times == 0  # the call was made, and failed
    assert (done["message"]["kind"], done["case_state"]) == ("refunded", "RESOLVED"), done["message"]
    (case,) = cases()
    assert case["state"] == "RESOLVED" and len(paid(rows)) == 1


@pytest.mark.db
def test_a_reopening_whose_answer_was_lost_is_one_dispute(chat_as, data, model, cases, rows, service, backend_http,
                                                          no_waits):
    chat = chat_as(data.fault("missing_item", "store_miss")["customer_id"])
    assert claim(chat, data, model)["message"]["kind"] == "refunded"
    service.deps.http = cut = Cut(backend_http, opening, lost=True)
    again = claim(chat, data, model)
    assert cut.times == 0
    assert (again["message"]["kind"], again["case_state"]) == ("already_refunded", "RESOLVED"), again["message"]
    (case,) = cases()
    reopened = rows("select 1 from support.case_events where case_id = %s and to_state = 'REOPENED' "
                    "and type = 'moved'", case["case_id"])
    assert len(reopened) == 1 and len(paid(rows)) == 1


@pytest.mark.db
@pytest.mark.parametrize("picked", [opening, to("ESCALATED")], ids=["opening the case", "to ESCALATED"])
def test_a_safety_message_gets_its_ticket_though_one_call_failed(chat_as, data, model, cases, rows, service,
                                                                 backend_http, no_waits, picked):
    model.intakes.append(draft(scope="safety", sentiment="negative", urgency="high"))
    service.deps.http = Cut(backend_http, picked)
    done = chat_as(data.orders[0]["customer_id"]).say("The delivery partner threatened to hit me")
    assert done["message"]["text"] == replies.SAFETY
    (case,) = cases()
    assert len(rows("select 1 from support.tickets where case_id = %s", case["case_id"])) == 1


@pytest.mark.db
def test_a_call_that_keeps_failing_is_still_trouble(chat_as, data, model, cases, rows, service, backend_http,
                                                    no_waits):
    chat = chat_as(data.fault("missing_item", "store_miss")["customer_id"])
    service.deps.http = cut = Cut(backend_http, to("DECIDING"), times=10)
    done = claim(chat, data, model)
    assert done["message"]["kind"] == "trouble" and cut.times == 10 - 1 - len(WAITS)
    assert paid(rows) == []
    cut.times = 0
    assert claim(chat, data, model)["message"]["kind"] == "refunded"  # the case is picked up where it stopped
    assert len(cases()) == 1 and len(paid(rows)) == 1
