"""c23 escalation & ticketing, hivemind's side: the ticket a person decides a case on.

- one ticket per case: the business keeps it (a unique case id); handing a case over again updates the same ticket.
- code fills every field of the case file (`handoff`): the issue, what was checked and on what evidence, what the
  rules allow, what was refused, open questions, the reason and the suggested next step; the parts of the claim an
  executive may approve. a report about a delivery partner carries the customer's words and the trip's records
  (5.4); a safety or legal message carries the customer's words, and so does a message no model could
  read because every free model's daily quota was used up.
- a model writes the handoff summary from the case file, never from the customer's chat, and the risk explanation
  from the risk check's signals (c15's model part); both for the executive only. an amount the case file does not
  hold, or no answer, and code writes them instead.
"""

import re
from typing import Any, Callable

from pydantic import BaseModel, Field

from hivemind_agents.backend_client import ActionRefused, BackendClient, BackendError
from hivemind_agents.capabilities.risk_investigator import WEIGHTS
from hivemind_agents.contracts import CaseRef, Decision, FactSheet, Finding, Issue
from hivemind_agents.llm import LLMUnavailable, ModelRouter
from hivemind_agents.wording import rupees

TRIES = 3
WAITS = (0.5, 1.5)
MAX_SUMMARY = 1500
MAX_EXPLANATION = 800

REASONS = {  # the escalation reason, in words for the executive
    "decided_a_person": "the rules or the approval router send this case to a person",
    "refused_at_action": "support's action was refused by the business's own re-check",
    "second_dispute": "the customer disputes the outcome a second time",
    "money_owed": "the coupon's rules give the customer more than the order got",
    "no_path_yet": "support has no way to settle this kind of case by itself",
    "partner_report": "a report about how a delivery partner behaved",
    "safety": "a safety matter",
    "legal": "a legal complaint",
    "unread": "support could not read the message: every free model's daily quota was used up",
}
SIGNALS = {  # what each risk signal means, for the executive
    "claim_velocity": "3 or more claims in 30 days with this one",
    "high_claim_ratio": "claims on 30% or more of delivered orders",
    "high_claim_value_share": "the claim is over 60% of the order's item total",
    "new_account_high_value": "an account under 7 days old claiming ₹500 or more",
    "linked_accounts_with_claims": "another account sharing a device, address or UPI id has claims",
    "linked_accounts": "another account shares a device, address or UPI id",
    "earlier_claim_rejected_by_person": "an earlier claim was rejected by a person",
}
assert set(SIGNALS) == set(WEIGHTS)

SUMMARY_SYSTEM = """You write the handoff summary a customer care executive reads first on a support ticket.

You get the case file as JSON. Write at most 120 words of plain sentences, in this order: the issue; what was \
checked and what the records show; what support did or could not do; open questions; the suggested next step; why a \
person decides. Use only facts in the case file. Write an amount only as the case file gives it. Do not guess why \
the customer wrote, do not accuse anyone, and do not decide the case: the executive does. as_of is the time the \
case was looked at: judge what is late, overdue or old by it, and by no other date.

Answer as JSON: {"summary": "..."}"""

RISK_SYSTEM = """You explain a support case's risk check to a customer care executive in at most 60 words.

You get the check's band, score, signals (each with what it means) and suggested handling as JSON. Say what the \
signals are, plainly. Say that this is not a finding of fraud and that the claim is decided on the records. Never \
suggest refusing the customer for the score alone. Use only what you are given.

Answer as JSON: {"explanation": "..."}"""


class HandoffSummary(BaseModel):
    summary: str = Field(max_length=2000)


class RiskNote(BaseModel):
    explanation: str = Field(max_length=1200)


# the case file


def _parts(decision: Decision | None) -> list[dict]:
    if decision is None:
        return []
    return [{k: p.get(k) for k in ("part", "name", "outcome", "max_amount_paise", "basis", "requires", "rule", "why")}
            for p in decision.eligibility.get("parts", [])]


def _checked(board: list[Finding]) -> list[dict]:
    return [{"check": f.capability, "type": f.type, "claim": f.claim, "evidence": f.evidence_refs[:3]}
            for f in board if f.type != "risk.assessment"][:12]


def risk_of(board: list[Finding]) -> dict | None:
    found = [f for f in board if f.type == "risk.assessment"]
    if not found:
        return None
    facts = found[-1].facts
    return {k: facts.get(k) for k in ("band", "score", "signals", "handling", "claim_value_paise",
                                      "order_item_total_paise")}


def next_step(reason: str, case_type: str, decision: Decision | None, refused: str | None,
              owed_paise: int | None) -> str:
    if reason in ("safety", "legal"):
        return "contact the customer through the business's own channel for this; nothing is paid from the chat"
    if reason == "unread":
        return ("read the customer's words and reply or ask them here; nothing was checked, and nothing can be paid "
                "from this ticket")
    if reason == "partner_report":
        return ("read the report with the trip's records and log the feedback; no money comes from the report "
                "itself")
    if reason == "money_owed" and owed_paise:
        return f"approve the coupon difference of {rupees(owed_paise)} if the order's records agree"
    if reason == "refused_at_action":
        return f"check the records again: the action was refused ({refused}); approve only what is still unpaid"
    if reason == "second_dispute":
        return "read the earlier decision records and the customer's new words; approve, reject or ask"
    if case_type == "cancellation":
        return "cancel only if the store has not handed the order to the delivery partner"
    if decision is not None and any(p.get("requires") == "human" for p in decision.eligibility.get("parts", [])):
        return "approve the parts the records support, up to what the rules allow; ask the customer if unclear"
    return "check the claim against the records; approve what they support, or ask the customer"


def handoff(case: CaseRef, issue: Issue, reason: str, *, sheet: FactSheet | None = None,
            decision: Decision | None = None, board: list[Finding] | None = None, refused: str | None = None,
            coupon: dict | None = None, customer_words: str | None = None, trip: dict | None = None) -> dict:
    """the case file the ticket carries; every field from code."""
    board = board or []
    claims = list(decision.inputs.get("claims", [])) if decision is not None else []
    owed = coupon.get("difference_paise") if coupon else None
    body: dict[str, Any] = {
        "case_type": case.case_type, "order_id": case.order_id, "as_of": case.at, "reason": reason,
        "reason_words": REASONS.get(reason, reason), "disputes": case.disputes,
        "claimed": {"items": issue.items_mentioned, "amount_paise": issue.claimed_amount_paise,
                    "money_to": issue.money_to, "photos": len(issue.photo_ids)},
        "claims": claims, "checked": _checked(board), "rules": _parts(decision),
        "route_why": decision.why if decision is not None else [],
        "open_questions": (list(sheet.gaps) + list(sheet.follow_ups)) if sheet is not None else [],
        "next_step": next_step(reason, case.case_type, decision, refused, owed),
    }
    risk = risk_of(board)
    if risk is not None:  # for the executive only; the customer is never told
        body["risk"] = risk
    if sheet is not None:
        body["records"] = {"verdict": sheet.verdict, "round": sheet.round, "source": sheet.source,
                           "facts": [f.get("statement") for f in sheet.facts][:10],
                           "contradictions": [c.get("why") for c in sheet.contradictions][:5]}
    if decision is not None and decision.review is not None:
        body["review"] = {"outcome": decision.review.outcome, "why": decision.review.why}
    if refused:
        body["refused"] = refused
    if coupon:
        body["coupon_code"] = issue.coupon_code
        body["coupon"] = coupon
    if customer_words is not None:  # a report or a message a person must read in the customer's own words (tokens)
        body["customer_words"] = customer_words
    if trip is not None:
        body["trip"] = trip
    return body


def trip_records(order_id: str | None, backend: BackendClient) -> dict | None:
    """the delivery trip's records for a partner report: who carried it, when, and what was noted."""
    if order_id is None:
        return None
    trip = backend.trip(order_id)
    if trip is None:
        return {"assigned": False}
    keep = ("trip_id", "rider_id", "store_id", "status", "assigned_at", "picked_up_at", "delivered_at", "eta_at",
            "distance_m")
    out = {"assigned": True, **{k: trip.get(k) for k in keep}, "evidence_id": trip.get("evidence_id")}
    proof = backend.proof_of_delivery(order_id)
    if proof:
        out["handover"] = {k: proof.get(k) for k in ("otp_verified", "bags_handed", "handed_bags", "handed_to",
                                                     "delivered_at")}
    notes = backend.partner_notes(order_id).get("notes", [])
    out["partner_notes"] = len(notes)  # the partner's free text: counted, never quoted (c11 reads it, not c23)
    return out


def special(case_id: str, case_type: str, reason: str, customer_words: str) -> dict:
    """the case file of a safety or legal message, or of one no model could read: no order, no checks."""
    return {"case_type": case_type, "order_id": None, "reason": reason, "reason_words": REASONS[reason],
            "customer_words": customer_words, "claims": [], "checked": [], "rules": [], "route_why": [],
            "open_questions": [], "next_step": next_step(reason, case_type, None, None, None)}


# the summary and the risk explanation


def _amounts(value: Any) -> set[int]:
    found: set[int] = set()
    if isinstance(value, dict):
        for k, v in value.items():
            if isinstance(v, int) and not isinstance(v, bool) and k.endswith("_paise"):
                found.add(v)
            else:
                found |= _amounts(v)
    elif isinstance(value, list):
        for v in value:
            found |= _amounts(v)
    return found


RUPEES = re.compile(r"₹\s?(\d[\d,]*(?:\.\d{1,2})?)")


def amounts_ok(text: str, case_file: dict) -> bool:
    """every amount the text names is one the case file holds."""
    allowed = _amounts(case_file)
    for match in RUPEES.finditer(text):
        paise = round(float(match.group(1).replace(",", "")) * 100)
        if paise not in allowed:
            return False
    return True


def code_summary(case_file: dict) -> str:
    label = case_file["case_type"].replace("_", " ")
    lines = [f"{label.capitalize()}" + (f" on {case_file['order_id']}." if case_file.get("order_id") else ".")]
    lines.append(f"Why a person: {case_file['reason_words']}.")
    if case_file.get("checked"):
        lines.append("Checked: " + "; ".join(c["claim"] for c in case_file["checked"][:6]))
    records = case_file.get("records")
    if records:
        lines.append(f"Records: verdict {records['verdict']}, {len(records['contradictions'])} contradiction(s).")
    for p in case_file.get("rules", [])[:6]:
        lines.append(f"Rules: {p['part']} → {p['outcome']}, up to {rupees(p['max_amount_paise'] or 0)}: {p['why']}")
    if case_file.get("refused"):
        lines.append(f"Refused: {case_file['refused']}")
    if case_file.get("open_questions"):
        lines.append("Open: " + "; ".join(case_file["open_questions"][:4]))
    lines.append(f"Next step: {case_file['next_step']}.")
    return "\n".join(lines)[:MAX_SUMMARY]


def _for_model(case_file: dict) -> dict:
    """the case file without the customer's own words: the model writes from the records."""
    return {k: v for k, v in case_file.items() if k != "customer_words"}


def summary(case_file: dict, llm: ModelRouter | None) -> tuple[str, str]:
    """(the handoff summary, who wrote it: model or code)."""
    if llm is None or case_file["reason"] in ("safety", "legal", "unread"):
        return code_summary(case_file), "code"
    import json

    try:
        answer = llm.structured("ticket_summary", SUMMARY_SYSTEM,
                                json.dumps(_for_model(case_file), ensure_ascii=False, default=str), HandoffSummary)
    except LLMUnavailable:
        return code_summary(case_file), "code"
    text = " ".join(answer.summary.split())
    if not text or len(text) > MAX_SUMMARY or not amounts_ok(text, case_file):
        return code_summary(case_file), "code"
    return text, "model"


def code_explanation(risk: dict) -> str:
    signals = "; ".join(SIGNALS.get(s, s) for s in risk.get("signals") or []) or "no signal"
    return (f"Risk band {risk['band']} (score {risk['score']:.2f}): {signals}. Suggested handling: "
            f"{str(risk['handling']).replace('_', ' ')}. This is not a finding of fraud; decide on the records.")


def risk_explanation(risk: dict | None, llm: ModelRouter | None) -> tuple[str | None, str]:
    """(the executive's explanation of the risk check, who wrote it); none when the case had no risk check."""
    if risk is None:
        return None, "none"
    if llm is None:
        return code_explanation(risk), "code"
    import json

    given = {**risk, "signals": [{"signal": s, "means": SIGNALS.get(s, s)} for s in risk.get("signals") or []]}
    try:
        answer = llm.structured("risk_explanation", RISK_SYSTEM, json.dumps(given, ensure_ascii=False), RiskNote)
    except LLMUnavailable:
        return code_explanation(risk), "code"
    text = " ".join(answer.explanation.split())
    if not text or len(text) > MAX_EXPLANATION or not amounts_ok(text, risk) or re.search(r"(?i)\bden(y|ied)\b", text):
        return code_explanation(risk), "code"
    return text, "model"


# the ticket


def open_ticket(backend: BackendClient, case_id: str, reason: str, summary_text: str, case_file: dict,
                explanation: str | None, sleep: Callable[[float], None]) -> dict:
    """the case's ticket, opened or updated (the business keeps one per case). raises ActionRefused or
    BackendError."""
    body = {"case_id": case_id, "reason": reason, "summary": summary_text, "handoff": case_file,
            "risk_explanation": explanation}
    for attempt in range(1, TRIES + 1):
        try:
            return backend.open_ticket(body)
        except ActionRefused:
            raise
        except BackendError:
            if attempt == TRIES:
                raise
            sleep(WAITS[attempt - 1])
    raise AssertionError("unreachable")
