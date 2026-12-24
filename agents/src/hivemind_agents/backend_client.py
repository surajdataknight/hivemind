"""the doorway to the business: hivemind reaches orders, delivery, promotions and cases only through these calls.

one client per run, bound to that run's case token. the customer is whoever the token names; no call here takes a
customer id.

a call that is safe to repeat (a read; opening or moving a case, where the business says a repeat changes nothing;
asking its rules) is tried again when the business gives no answer or a 5xx. the rest go once here: an action and a
ticket have tries of their own, a check's calls are tried again with the check, and a ticket's event or a photo sent
twice would be kept twice.
"""

import copy
import time
from typing import Any, Protocol
from collections.abc import Callable

from opentelemetry.trace import Span

from hivemind_agents import evidence
from hivemind_agents.tracing import Tracer, trace_headers

# (case id, operation, body): keeps a read as proof for the case it was made for
Ledger = Callable[[str, str, dict], None]

CALL_S = 3.0        # one call's time limit (cli.py); real calls have taken 0.2 s at most
WAITS = (0.5, 1.5)  # seconds before each repeat of a call that is safe to repeat; their number caps the repeats
REPEAT_S = 8.0      # no repeat that could end later than this after its call's first try began


class Http(Protocol):
    def request(self, method: str, url: str, **kwargs: Any) -> Any: ...


class BackendError(Exception):
    """the backend could not answer (down, timeout, or an error that is not about the request itself)."""


class NotFound(Exception):
    pass


class ActionRefused(Exception):
    """the business said no to an action (a re-check failed, the key was used for another request, the case is not
    being decided): asking again would get the same answer."""

    def __init__(self, operation: str, status: int, detail: str):
        super().__init__(f"{operation}: http {status}: {detail}")
        self.status, self.detail = status, detail


class BackendClient:
    def __init__(self, http: Http, case_token: str, tracer: Tracer, ledger: Ledger | None = None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic):
        self._http = http
        self._auth = {"Authorization": f"Bearer {case_token}"}
        self._tracer = tracer
        self._ledger = ledger
        self._sleep = sleep
        self._clock = clock
        self._repeats = True
        self.case_id: str | None = None  # the case being worked: every read is kept as proof for it
        self._closed = False

    def for_case(self, case_id: str) -> "BackendClient":
        """a client of its own for one check: its reads stay proof for this case, whatever the run works on next. its
        calls go once: the scheduler tries the whole check again."""
        mine = copy.copy(self)
        mine.case_id, mine._closed, mine._repeats = case_id, False, False
        return mine

    def close(self) -> None:
        """no further reads: a check given up on (timed out or cancelled) can no longer add proof to the case."""
        self._closed = True

    def _call(self, operation: str, method: str, path: str, *, params: dict | None = None,
              body: dict | None = None, key: str | None = None, refusable: bool = False,
              repeat: bool | None = None) -> dict:
        if self._closed:
            raise BackendError(f"{operation}: the check was stopped")
        headers = {**self._auth, **trace_headers()}
        if key:
            headers["Idempotency-Key"] = key
        if self.case_id:
            headers["X-Case-Id"] = self.case_id
        with self._tracer.tool(operation) as span:
            span.set_attribute("http.request.method", method)
            span.set_attribute("url.path", path)
            request = {"params": params, "json": body, "headers": headers}
            again = method == "GET" if repeat is None else repeat
            response = self._send(operation, method, path, request, span, again and self._repeats)
            span.set_attribute("http.response.status_code", response.status_code)
            # an action the business refused (or a photo it would not take), not a failure
            if (key or refusable) and 400 <= response.status_code < 500:
                detail = _detail(response)
                span.set_attribute("hivemind.action.refused", detail[:200])
                raise ActionRefused(operation, response.status_code, detail)
            if response.status_code >= 400 and response.status_code != 404:
                raise BackendError(f"{operation}: http {response.status_code}")
            data = response.json()
            if "evidence_id" in data:
                span.set_attribute("hivemind.evidence_id", data["evidence_id"])
                if not evidence.matches(data):
                    raise BackendError(f"{operation}: the evidence id does not match the body")
                if self.case_id and self._ledger and not self._closed:
                    self._ledger(self.case_id, operation, data)
        if response.status_code == 404:  # an answer, not a failure: raised outside the span
            raise NotFound(operation)
        return data

    def _send(self, operation: str, method: str, path: str, request: dict, span: Span, repeat: bool) -> Any:
        """the business's answer. no answer or a 5xx is tried again when that is safe, while a further try would end
        within REPEAT_S of the first one's start."""
        start, tries = self._clock(), 0
        while True:
            tries += 1
            failure = response = None
            try:
                response = self._http.request(method, path, **request)
            except Exception as exc:
                failure = exc
            if tries > 1:
                span.set_attribute("hivemind.backend.tries", tries)
            if response is not None and response.status_code < 500:
                return response
            wait = WAITS[tries - 1] if repeat and tries <= len(WAITS) else None
            if wait is None or self._clock() - start + wait + CALL_S > REPEAT_S:
                if failure is not None:
                    raise BackendError(f"{operation}: {type(failure).__name__}") from failure
                return response
            self._sleep(wait)

    # identity
    def me(self) -> dict:
        return self._call("getMe", "GET", "/v1/me")

    def clock(self) -> dict:
        return self._call("getClock", "GET", "/v1/clock")

    # orders and delivery
    def my_orders(self, limit: int = 5) -> dict:
        return self._call("listMyOrders", "GET", "/v1/me/orders", params={"limit": limit})

    def order(self, order_id: str) -> dict:
        return self._call("getOrder", "GET", f"/v1/orders/{order_id}")

    def trip(self, order_id: str) -> dict | None:
        try:
            return self._call("getOrderTrip", "GET", f"/v1/orders/{order_id}/trip")
        except NotFound:
            return None  # no delivery partner assigned yet

    def proof_of_delivery(self, order_id: str) -> dict | None:
        try:
            return self._call("getProofOfDelivery", "GET", f"/v1/orders/{order_id}/pod")
        except NotFound:
            return None  # not handed over yet

    def partner_notes(self, order_id: str) -> dict:
        return self._call("listPartnerNotes", "GET", f"/v1/orders/{order_id}/partner-notes")

    # store and inventory
    def scans(self, order_id: str) -> dict:
        return self._call("getOrderScans", "GET", f"/v1/orders/{order_id}/scans")

    def store_incidents(self, store_id: str, since: str, until: str) -> dict:
        return self._call("listStoreIncidents", "GET", f"/v1/stores/{store_id}/incidents",
                          params={"since": since, "until": until})

    def stock_events(self, store_id: str, sku: str, since: str, until: str) -> dict:
        return self._call("listStockEvents", "GET", f"/v1/stores/{store_id}/stock-events",
                          params={"sku": sku, "since": since, "until": until})

    # payments and refunds
    def payments(self, order_id: str) -> dict:
        return self._call("listOrderPayments", "GET", f"/v1/orders/{order_id}/payments")

    def refunds(self, order_id: str) -> dict:
        return self._call("listOrderRefunds", "GET", f"/v1/orders/{order_id}/refunds")

    # the customer's support profile and risk signals: counts only
    def support_profile(self, window_days: int = 180) -> dict:
        return self._call("getSupportProfile", "GET", "/v1/me/support-profile", params={"window_days": window_days})

    def risk_signals(self, window_days: int = 180) -> dict:
        return self._call("getRiskSignals", "GET", "/v1/me/risk-signals", params={"window_days": window_days})

    # promotions
    def my_redemptions(self, limit: int = 20) -> dict:
        return self._call("listMyRedemptions", "GET", "/v1/me/redemptions", params={"limit": limit})

    def evaluate_promotion(self, order_id: str, code: str) -> dict:
        return self._call("evaluatePromotion", "GET", f"/v1/orders/{order_id}/promotion-evaluation",
                          params={"code": code})

    def offer(self, code: str) -> dict:
        return self._call("getOffer", "GET", f"/v1/promotions/offers/{code}")

    # catalog: the same for every customer and seldom changed, so read once in 10 minutes for the whole process
    def products(self) -> list[dict]:
        now = time.monotonic()
        if _PRODUCTS["rows"] is None or now - _PRODUCTS["at"] > PRODUCTS_S:
            _PRODUCTS["rows"] = self._call("listProducts", "GET", "/v1/catalog/products")["products"]
            _PRODUCTS["at"] = now
        return _PRODUCTS["rows"]

    # policy
    def policy_sections(self, issue_type: str) -> dict:
        return self._call("listPolicySections", "GET", "/v1/policy/sections", params={"issue_type": issue_type})

    # cases
    def open_case(self, case_type: str, order_id: str | None, reopen: bool = False) -> dict:
        return self._call("openCase", "POST", "/v1/cases",
                          body={"issue_type": case_type, "order_id": order_id, "reopen": reopen}, repeat=True)

    def move_case(self, case_id: str, state: str, reason: str | None = None) -> dict:
        return self._call("moveCase", "POST", f"/v1/cases/{case_id}/state", body={"state": state, "reason": reason},
                          repeat=True)

    def reopen_case(self, case_id: str, reason: str) -> dict:
        """a resolved case looked at again. ActionRefused when it is not resolved, or another about it is open."""
        return self._call("moveCase", "POST", f"/v1/cases/{case_id}/state",
                          body={"state": "REOPENED", "reason": reason}, refusable=True, repeat=True)

    def move_decided_case(self, case_id: str, state: str, reason: str) -> dict:
        """a move that carries out a person's decision. ActionRefused when the case is past it."""
        return self._call("moveCase", "POST", f"/v1/cases/{case_id}/state", body={"state": state, "reason": reason},
                          refusable=True, repeat=True)

    def answer_case(self, case_id: str, back_to: str) -> dict:
        """a case that waited for the customer goes back to the person who asked. ActionRefused when it no longer
        waits: it was settled meanwhile."""
        return self._call("moveCase", "POST", f"/v1/cases/{case_id}/state",
                          body={"state": back_to, "reason": "customer_answered"}, refusable=True, repeat=True)

    # what the business's rules allow on a case, and its actions: each action carries a key, so asking
    # again with the same key never does it twice
    def eligibility(self, case_id: str, inputs: dict) -> dict:
        return self._call("evaluateEligibility", "POST", f"/v1/cases/{case_id}/eligibility", body=inputs,
                          repeat=True)

    def refund(self, body: dict, key: str) -> dict:
        return self._call("refundToSource", "POST", "/v1/actions/refunds", body=body, key=key)

    def wallet_credit(self, body: dict, key: str) -> dict:
        return self._call("creditWallet", "POST", "/v1/actions/wallet-credits", body=body, key=key)

    def cancel(self, body: dict, key: str) -> dict:
        return self._call("cancelOrder", "POST", "/v1/actions/cancellations", body=body, key=key)

    def record_outcome(self, body: dict, key: str) -> dict:
        return self._call("recordOutcome", "POST", "/v1/actions/outcomes", body=body, key=key)

    # tickets: one per case a person decides; what the customer says later is added to it
    def open_ticket(self, body: dict) -> dict:
        """ActionRefused when the case is not waiting for a person."""
        return self._call("openTicket", "POST", "/v1/tickets", body=body, refusable=True)

    def reword_ticket(self, ticket_id: str, body: dict) -> dict:
        """ActionRefused when the ticket was decided, or handed over again, meanwhile."""
        return self._call("rewordTicket", "PATCH", f"/v1/tickets/{ticket_id}/words", body=body, refusable=True)

    def ticket_event(self, ticket_id: str, body: dict) -> dict:
        """ActionRefused when the ticket is not in a state that takes this event."""
        return self._call("addTicketEvent", "POST", f"/v1/tickets/{ticket_id}/events", body=body, refusable=True)

    # the business's events, read with hivemind's service token (no customer); the relay asks again at its next turn
    def events(self, after: int, limit: int = 50) -> dict:
        return self._call("listEvents", "GET", "/v1/events", params={"after": after, "limit": limit}, repeat=False)

    # photos the customer sends: kept by the business; a case takes its customer's, each once
    def upload_photo(self, content_type: str, data_base64: str) -> dict:
        """the photo as the business keeps it; ActionRefused when it is not a photo it takes."""
        return self._call("uploadAttachment", "POST", "/v1/attachments",
                          body={"content_type": content_type, "data_base64": data_base64}, refusable=True)

    def attach_photos(self, case_id: str, attachment_ids: list[str]) -> dict:
        """ActionRefused when a photo is not the customer's (404) or another case has it (409)."""
        return self._call("attachToCase", "POST", f"/v1/cases/{case_id}/attachments",
                          body={"attachment_ids": attachment_ids}, refusable=True)

    def photo(self, attachment_id: str) -> dict:
        return self._call("getAttachment", "GET", f"/v1/attachments/{attachment_id}")


PRODUCTS_S = 600.0
_PRODUCTS: dict[str, Any] = {"rows": None, "at": 0.0}


def _detail(response: Any) -> str:
    try:
        return str(response.json().get("detail", ""))
    except Exception:  # noqa: BLE001
        return ""
