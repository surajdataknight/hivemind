"""c4 case manager: owns each case's life (blueprint c4).

- one case per issue: the business keeps at most one open case per customer, order and issue type; a new message
  about the same problem attaches to the open case.
- states: the business holds the case and refuses an illegal move (backend `cases.py`); this build makes the moves
  below, each with a reason kept in the case's history.
- one run per case: before a case is worked, this run takes its lease (`CaseStore.acquire`); while another run
  holds it, this one leaves the case alone.
- a dispute (blueprint 4.5): a new message about a claim whose case was resolved reopens that case. the first time,
  the case is worked again and its decision reviewed (c20); the second time, a person decides.
"""

from hivemind_agents.backend_client import ActionRefused, BackendClient
from hivemind_agents.contracts import CaseRef, Issue

WITH_A_PERSON = ("AWAITING_HUMAN", "ESCALATED")  # a person decides next; hivemind does not touch it
IN_HAND = ("ACTIONING",)                          # money or an order is being changed; nothing else may start
STARTS_AGAIN = ("OPEN", "REOPENED", "AWAITING_CUSTOMER", "PENDING_SYSTEM")
# INVESTIGATING or DECIDING: a run before this one stopped part-way; this run carries on from there
# the claims whose outcome a customer can dispute; a question (where is my order, a coupon) or a cancellation is
# answered again from the records instead
DISPUTABLE = ("item_missing_or_wrong", "quality", "refund", "payment_failed")
DISPUTES_BEFORE_A_PERSON = 2


def open_case(issue: Issue, backend: BackendClient) -> CaseRef:
    """the open case for this issue: opened if there is none, or the resolved one reopened for a claim. from here
    on, reads are proof for this case."""
    row = backend.open_case(issue.case_type, issue.order_id, reopen=issue.case_type in DISPUTABLE)
    backend.case_id = row["case_id"]
    return CaseRef(case_id=row["case_id"], case_type=row["issue_type"], order_id=row["order_id"],
                   state=row["state"], opened=row["opened"], disputes=row.get("disputes", 0),
                   ticket_id=row.get("ticket_id"))


def link_photos(case: CaseRef, issue: Issue, backend: BackendClient) -> Issue:
    """the photos the customer sent for this problem go with its case, one at a time, so a photo the business will
    not give this case (not the customer's, or another case's) is left out and the others still count."""
    kept = []
    for attachment_id in issue.photo_ids:
        try:
            backend.attach_photos(case.case_id, [attachment_id])
            kept.append(attachment_id)
        except ActionRefused:
            continue
    return issue if kept == issue.photo_ids else issue.model_copy(update={"photo_ids": kept})


def second_dispute(case: CaseRef) -> bool:
    """reopened again after a second outcome: a person decides (blueprint 4.5: always on a second dispute)."""
    return case.state == "REOPENED" and case.disputes >= DISPUTES_BEFORE_A_PERSON


def move(case: CaseRef, state: str, backend: BackendClient, reason: str | None = None) -> CaseRef:
    row = backend.move_case(case.case_id, state, reason)
    return case.model_copy(update={"state": row["state"]})


def start(case: CaseRef, backend: BackendClient) -> CaseRef:
    """a new case, or one waiting on the customer or on a system, is looked at again."""
    return move(case, "INVESTIGATING", backend) if case.state in STARTS_AGAIN else case


def finish(case: CaseRef, backend: BackendClient) -> None:
    """the run is done with this case: reads after this are not proof for it."""
    if backend.case_id == case.case_id:
        backend.case_id = None
