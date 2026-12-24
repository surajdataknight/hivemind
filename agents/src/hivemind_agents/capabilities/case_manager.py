"""the case manager: owns each case's life.

- one case per issue: the business keeps at most one open case per customer, order and issue type; a new message
  about the same problem attaches to the open case.
- states: the business holds the case and refuses an illegal move (backend `cases.py`); this build makes the moves
  below, each with a reason kept in the case's history.
- one run per case: before a case is worked, this run takes its lease (`CaseStore.acquire`); while another run
  holds it, this one leaves the case alone.
- a run cut off part-way (its process died): once its lease has run out, the next run of the case carries on. one
  cut off while acting goes back to the start and acts again under the same key, so the business hands back what was
  already done and nothing is done twice; a case a person decided is the paused case's to act on (ticket_graph).
- a dispute: a new message about a claim whose case was resolved reopens that case. the first time,
  the case is worked again and its decision reviewed; the second time, a person decides.
- asked again in the same chat (conversation.py): the question stays on its case, which opens again, and a dispute
  reopens the case it is about. a claim for other items of the order is a new claim, with a case of its own.
"""

from hivemind_agents.backend_client import ActionRefused, BackendClient
from hivemind_agents.contracts import CaseRef, Issue

WITH_A_PERSON = ("AWAITING_HUMAN", "ESCALATED")  # a person decides next; hivemind does not touch it
STARTS_AGAIN = ("OPEN", "REOPENED", "AWAITING_CUSTOMER", "PENDING_SYSTEM")
# INVESTIGATING or DECIDING: a run before this one stopped part-way; this run carries on from there
# the claims whose outcome a customer can dispute; a question (where is my order, a coupon) or a cancellation is
# answered again from the records instead
DISPUTABLE = ("item_missing_or_wrong", "quality", "refund", "payment_failed")
DISPUTES_BEFORE_A_PERSON = 2


def open_case(issue: Issue, backend: BackendClient, again: bool = False) -> CaseRef:
    """the open case for this issue: opened if there is none, or the resolved one reopened for a claim or a question
    asked again in its chat. a message run again (`again`: its first run was cut off) never reopens a claim's case:
    the customer did not write again. from here on, reads are proof for this case."""
    disputable = issue.case_type in DISPUTABLE
    if issue.follows and not (disputable and again):
        try:
            backend.reopen_case(issue.follows, "customer_disputes" if disputable else "asked_again")
        except ActionRefused:
            pass  # still open, or closed for good: the business gives the open one, or a new one
    row = backend.open_case(issue.case_type, issue.order_id, reopen=disputable and not again and not issue.another)
    backend.case_id = row["case_id"]
    return CaseRef(case_id=row["case_id"], case_type=row["issue_type"], order_id=row["order_id"],
                   state=row["state"], opened=row["opened"], disputes=row.get("disputes", 0),
                   ticket_id=row.get("ticket_id"), ticket_status=row.get("ticket_status"), at=row.get("updated_at"))


def in_hand(case: CaseRef) -> bool:
    """a person decided and the paused case is carrying it out: nothing else may start."""
    return case.state in ("ACTIONING", "DECIDING") and case.ticket_status in ("APPROVED", "REJECTED")


def attach(case_id: str, photo_ids: list[str], backend: BackendClient) -> list[str]:
    """the customer's photos go with the case, one at a time, so a photo the business will not give this case (not
    the customer's, or another case's) is left out and the others still count; the ones it took."""
    kept = []
    for attachment_id in photo_ids:
        try:
            backend.attach_photos(case_id, [attachment_id])
            kept.append(attachment_id)
        except ActionRefused:
            continue
    return kept


def link_photos(case: CaseRef, issue: Issue, backend: BackendClient) -> Issue:
    """the issue with the photos its case took."""
    kept = attach(case.case_id, issue.photo_ids, backend)
    return issue if kept == issue.photo_ids else issue.model_copy(update={"photo_ids": kept})


def photos_before(case_id: str, cases) -> list[str]:
    """the photos an earlier look at the case read, oldest first (at most three, as a message brings)."""
    seen = [f.facts.get("attachment_id") for f in cases.findings(case_id) if f.type == "media.photo"]
    return list(dict.fromkeys(a for a in seen if a))[:3]


def second_dispute(case: CaseRef) -> bool:
    """reopened again after a second outcome: a person decides (always on a second dispute)."""
    return (case.case_type in DISPUTABLE and case.state == "REOPENED"
            and case.disputes >= DISPUTES_BEFORE_A_PERSON)


def move(case: CaseRef, state: str, backend: BackendClient, reason: str | None = None) -> CaseRef:
    row = backend.move_case(case.case_id, state, reason)
    return case.model_copy(update={"state": row["state"], "at": row.get("updated_at") or case.at})


def start(case: CaseRef, backend: BackendClient) -> CaseRef:
    """a new case, or one waiting on the customer or on a system, is looked at again; so is one whose run was cut
    off while acting (this run holds its lease, so that run is over). either way an earlier run may have acted."""
    if case.state in ("ACTIONING", "PENDING_SYSTEM"):
        case = case.model_copy(update={"was_acting": True})
    if case.state == "ACTIONING":
        case = move(case, "PENDING_SYSTEM", backend, "run_cut_off")
    return move(case, "INVESTIGATING", backend) if case.state in STARTS_AGAIN else case


def finish(case: CaseRef, backend: BackendClient) -> None:
    """the run is done with this case: reads after this are not proof for it."""
    if backend.case_id == case.case_id:
        backend.case_id = None
