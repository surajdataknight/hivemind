"""the action gateway, hivemind's side: the only way hivemind changes anything at the business.

every action carries a key (`<case>:remedy:<n>`, `<case>:cancel`, `<case>:outcome:<n>`, and `<case>:approval:<id>`
for what an executive approved; a remedy's n is 1, plus one for each time the customer reopened the case, so a
disputed case can be paid what its new decision allows).
when the business cannot be reached or does not answer in time, the same request goes again under the same key: if
the first one went through, the business hands back its first answer and nothing is done twice. after
its tries the case waits on the system, and the request is kept for the sweep to send again (sweep.py); so is one
the business answered when the case cannot be moved after it (the business down), with its answer. a
refusal (the business's own re-check says no) is not tried again; a person decides. a part already paid is never
paid again, whichever key asks (the business's own check).

the decision record goes with the action: the business keeps it in the same database step as the money.
"""

import random
from collections.abc import Callable

from hivemind_agents.backend_client import ActionRefused, BackendClient, BackendError
from hivemind_agents.contracts import CaseRef, Decision, FactSheet, Issue

TRIES = 3
WAITS = (0.5, 1.5)  # seconds before the second and third tries


class StillPending(BackendError):
    """the business did not answer after every try: the case waits on the system. `request`: what was sent
    (operation, key, body), to send again later under the same key."""

    def __init__(self, message: str, request: dict | None = None):
        super().__init__(message)
        self.request = request


def remedy_key(case_id: str, disputes: int = 0) -> str:
    return f"{case_id}:remedy:{disputes + 1}"


def outcome_key(case_id: str, rng: random.Random) -> str:
    return f"{case_id}:outcome:{rng.randrange(1, 1_000_000)}"


def record(case: CaseRef, issue: Issue, sheet: FactSheet | None, decision: Decision) -> dict:
    """what was decided and on what; the business adds the actions, the rules version and the
    hash chain."""
    body: dict = {
        "issue": {"type": case.case_type, "order_id": case.order_id, "items_mentioned": issue.items_mentioned,
                  "money_to": issue.money_to},
        "inputs": decision.inputs,
        "eligibility": {"rules_version": decision.eligibility.get("rules_version"),
                        "parts": [{k: p.get(k) for k in ("part", "outcome", "allowed", "max_amount_paise", "basis",
                                                          "requires", "rule", "why", "policy_refs")}
                                  for p in decision.eligibility.get("parts", [])]},
        "route": decision.route, "route_why": decision.why,
    }
    if sheet is not None:
        body["fact_sheet"] = {"verdict": sheet.verdict, "claims": sheet.claims,
                              "contradictions": len(sheet.contradictions), "facts": len(sheet.facts)}
    if decision.review is not None:
        body["review"] = decision.review.model_dump(mode="json")
    if decision.proposal is not None:
        p = decision.proposal
        body["proposal"] = {"kind": p.kind, "destination": p.destination, "total_paise": p.total_paise,
                            "parts": [x.model_dump() for x in p.parts], "rationale_summary": p.rationale_summary,
                            "explanation_points": p.explanation_points, "source": p.source, "note": p.note}
    return body


def refund_of(made: dict | None) -> dict | None:
    """the refund in the business's answer to an action: a cancellation carries it inside."""
    return made.get("refund") if made and made.get("status") == "CANCELLED" else made


def refund_kind(refund: dict) -> str:
    return "wallet_credited" if refund["destination"] == "wallet" else "refunded"


def retried(call: Callable[[], dict], sleep: Callable[[float], None]) -> dict:
    """the call, tried up to TRIES times with a wait between; the last BackendError when none got an answer."""
    for attempt in range(1, TRIES):
        try:
            return call()
        except BackendError:
            sleep(WAITS[attempt - 1])
    return call()


def again(call: Callable[[], dict], sleep: Callable[[float], None], request: dict | None = None) -> dict:
    try:
        return retried(call, sleep)
    except BackendError as exc:
        raise StillPending(str(exc), request) from exc


def send(backend: BackendClient, request: dict) -> dict:
    """one try of a request (operation, key, body). raises ActionRefused or BackendError."""
    operation = {"refund": backend.refund, "wallet_credit": backend.wallet_credit, "cancel": backend.cancel}
    return operation[request["operation"]](request["body"], request["key"])


def cancel_request(case_id: str, inputs: dict, body: dict) -> dict:
    return {"operation": "cancel", "key": f"{case_id}:cancel",
            "body": {"case_id": case_id, "eligibility": inputs, "decision": body}}


def request_for(case_id: str, decision: Decision, body: dict, disputes: int = 0) -> dict:
    """the refund, wallet credit or cancellation the decision proposes, as it is sent (operation, key, body)."""
    p = decision.proposal
    assert p is not None  # support acts alone only on a proposal
    if p.kind == "cancel":
        return cancel_request(case_id, decision.inputs, body)
    return {"operation": "refund" if p.destination == "refund_to_source" else "wallet_credit",
            "key": remedy_key(case_id, disputes),
            "body": {"case_id": case_id,
                     "parts": [{"part": x.part, "amount_paise": x.amount_paise} for x in p.parts],
                     "eligibility": decision.inputs, "decision": body}}


def act(request: dict, backend: BackendClient, sleep: Callable[[float], None]) -> dict:
    """sends the request with its tries. raises ActionRefused or StillPending."""
    return again(lambda: send(backend, request), sleep, request)


def cancelled_before(request: dict, backend: BackendClient, sleep: Callable[[float], None]) -> dict | None:
    """the case's own cancellation (`cancel_request`), if an earlier run made it: the same key gets the business's
    first answer back. None when it never went through (the business's re-check refuses). raises StillPending."""
    try:
        return again(lambda: send(backend, request), sleep, request)
    except ActionRefused:
        return None


def keep_outcome(case_id: str, outcome: str, body: dict, backend: BackendClient, rng: random.Random,
                 sleep: Callable[[float], None]) -> dict:
    """a decision that moves no money, kept like any other. raises ActionRefused or StillPending."""
    key = outcome_key(case_id, rng)
    return again(lambda: backend.record_outcome({"case_id": case_id, "outcome": outcome, "decision": body}, key),
                  sleep)
