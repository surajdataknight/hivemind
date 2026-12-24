"""response shapes of the read apis. these models are the source of the openapi contract."""

from datetime import datetime, UTC
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field

# every time leaves the api as rfc 3339 utc ("...Z")
UtcDatetime = Annotated[datetime, AfterValidator(lambda d: d.astimezone(UTC))]
Paise = Annotated[int, Field(description="money in integer paise (1 rupee = 100 paise)")]


class Problem(BaseModel):
    """rfc 9457 problem details."""

    type: str
    title: str
    status: int
    detail: str | None = None
    instance: str | None = None


class Evidenced(BaseModel):
    evidence_id: str = Field(description="ev_ + the first 32 hex characters of the sha-256 of the "
                                         "body without this field")


# orders


class OrderLine(BaseModel):
    line_no: int
    sku: str
    name: str
    brand: str | None = Field(description="the product's brand, which its name starts with; null "
                                                 "when not in the catalog")
    qty: int
    unit_paise: Paise
    status: Literal["ORDERED", "UNAVAILABLE", "SUBSTITUTED"]


class StatusChange(BaseModel):
    seq: int
    status: str
    at: UtcDatetime


OrderStatus = Literal[
    "PLACED", "CONFIRMED", "PACKING", "PACKED", "OUT_FOR_DELIVERY", "DELIVERED", "CANCELLED", "PARTIALLY_FULFILLED"
]


class Order(BaseModel):
    order_id: str
    customer_id: str
    store_id: str
    address_id: str
    status: OrderStatus
    item_total_paise: Paise
    discount_paise: Paise
    delivery_fee_paise: Paise
    total_paise: Paise
    coupon_code: str | None
    placed_at: UtcDatetime
    promised_by: UtcDatetime
    delivered_at: UtcDatetime | None
    cancelled_at: UtcDatetime | None
    lines: list[OrderLine]
    status_history: list[StatusChange]


class OrderResponse(Order, Evidenced):
    pass


class OrderSummary(BaseModel):
    order_id: str
    store_id: str
    status: OrderStatus
    total_paise: Paise
    placed_at: UtcDatetime
    delivered_at: UtcDatetime | None


class OrderHistory(BaseModel):
    customer_id: str
    orders: list[OrderSummary]


class OrderHistoryResponse(OrderHistory, Evidenced):
    pass


# store & inventory


class Scan(BaseModel):
    scan_id: str
    sku: str
    event: Literal["picked", "packed"]
    qty: int
    bag: int | None
    picker: str
    at: UtcDatetime


class MissingScan(BaseModel):
    sku: str
    line_no: int
    expected: Literal["picked", "packed"]


class Scans(BaseModel):
    order_id: str
    store_id: str
    scans: list[Scan]
    missing_scans: list[MissingScan] = Field(
        description="ordered lines without the scan their stage needs; empty until the order is packed"
    )


class ScansResponse(Scans, Evidenced):
    pass


class Incident(BaseModel):
    incident_id: str
    type: Literal["out_of_stock", "damaged_stock", "power_cut", "staff_shortage"]
    sku: str | None
    description: str
    at: UtcDatetime


class Incidents(BaseModel):
    store_id: str
    since: UtcDatetime
    until: UtcDatetime
    incidents: list[Incident]


class IncidentsResponse(Incidents, Evidenced):
    pass


class StockEvent(BaseModel):
    event_id: str
    sku: str
    event_type: Literal["restock", "stock_out", "adjust"]
    qty_delta: int
    at: UtcDatetime


class StockEvents(BaseModel):
    store_id: str
    sku: str
    since: UtcDatetime
    until: UtcDatetime
    events: list[StockEvent]


class StockEventsResponse(StockEvents, Evidenced):
    pass


# delivery


class GpsPoint(BaseModel):
    seq: int
    at: UtcDatetime
    lat: float
    lng: float


class Trip(BaseModel):
    order_id: str
    trip_id: str
    rider_id: str
    store_id: str
    status: Literal["ASSIGNED", "PICKED_UP", "DELIVERED", "CANCELLED"]
    assigned_at: UtcDatetime
    picked_up_at: UtcDatetime | None
    delivered_at: UtcDatetime | None
    eta_at: UtcDatetime
    distance_m: int
    gps_points: list[GpsPoint]


class TripResponse(Trip, Evidenced):
    pass


class ProofOfDelivery(BaseModel):
    order_id: str
    trip_id: str
    otp_verified: bool
    bags_handed: int
    handed_bags: list[int] = Field(description="the bags handed over, by the numbers the packing scans gave them")
    handed_to: Literal["customer", "family_member", "security"]
    delivered_at: UtcDatetime


class ProofOfDeliveryResponse(ProofOfDelivery, Evidenced):
    pass


class PartnerNote(BaseModel):
    note_id: str
    trip_id: str
    text: str = Field(description="free text from the delivery partner; untrusted input")
    at: UtcDatetime


class PartnerNotes(BaseModel):
    order_id: str
    notes: list[PartnerNote]


class PartnerNotesResponse(PartnerNotes, Evidenced):
    pass


# payments and refunds


class Capture(BaseModel):
    capture_id: str
    amount_paise: Paise
    gateway_ref: str
    captured_at: UtcDatetime


class GatewayEvent(BaseModel):
    event_id: str
    type: Literal["debit_success", "debit_failed", "capture", "reversal"]
    amount_paise: Paise
    gateway_ref: str
    at: UtcDatetime


class PaymentIntent(BaseModel):
    intent_id: str
    method: Literal["upi", "card", "wallet"]
    instrument_ref: str
    amount_paise: Paise
    status: Literal["created", "succeeded", "failed"]
    created_at: UtcDatetime
    captures: list[Capture]
    gateway_events: list[GatewayEvent]


class Payments(BaseModel):
    order_id: str
    intents: list[PaymentIntent]


class PaymentsResponse(Payments, Evidenced):
    pass


class Refund(BaseModel):
    refund_id: str
    amount_paise: Paise
    destination: Literal["source", "wallet"]
    status: Literal["INITIATED", "SUBMITTED_TO_GATEWAY", "COMPLETED", "FAILED", "RETRYING", "COMPENSATED"]
    reason: str
    case_id: str | None
    created_at: UtcDatetime


class Refunds(BaseModel):
    order_id: str
    refunds: list[Refund]


class RefundsResponse(Refunds, Evidenced):
    pass


# support profile: the customer's earlier support cases, counted. counts only, no text


ClaimType = Literal["item_missing_or_wrong", "quality", "refund"]


class ClaimCounts(BaseModel):
    item_missing_or_wrong: int
    quality: int
    refund: int


class PastResolution(BaseModel):
    issue_type: ClaimType
    outcome: Literal["refunded", "turned_down", "decided_by_person"]
    refunded_paise: Paise
    closed_at: UtcDatetime


class SupportProfile(BaseModel):
    customer_id: str
    window_days: int
    since: UtcDatetime
    account_age_days: int
    orders: int = Field(description="orders placed in the window")
    delivered_orders: int = Field(description="orders delivered in the window")
    claims: int = Field(description="closed or resolved claim cases (missing or wrong item, quality, refund) opened "
                                    "in the window")
    claims_last_30_days: int
    claims_by_type: ClaimCounts
    refunded_by_rules: int = Field(description="claims refunded without a person")
    turned_down: int = Field(description="claims closed with no refund and no person")
    escalated: int = Field(description="claims a person decided on a ticket")
    escalations_approved: int
    escalations_rejected: int
    refunded_paise: Paise = Field(description="money refunded for the window's claims")
    open_cases: int = Field(description="the customer's cases still open now, of any type, this one included")
    last_resolutions: list[PastResolution] = Field(description="the last 3 closed claims, newest first")


class SupportProfileResponse(SupportProfile, Evidenced):
    pass


# risk signals: accounts that share a device, an address or a upi id with this customer


class LinkedAccounts(BaseModel):
    link_type: Literal["device", "address", "upi"]
    accounts: int = Field(description="other accounts sharing it")
    accounts_with_claims: int = Field(description="of those, the accounts with a claim in the window")
    claims: int = Field(description="their claims in the window, together")


class RiskSignals(BaseModel):
    customer_id: str
    window_days: int
    since: UtcDatetime
    account_age_days: int
    links: list[LinkedAccounts] = Field(description="one row per kind of link, always all three")


class RiskSignalsResponse(RiskSignals, Evidenced):
    pass


# clock


class Clock(BaseModel):
    now: UtcDatetime = Field(description="the simulated business's current time: the moment its made-up data ends")


class ClockResponse(Clock, Evidenced):
    pass


# identity: the fake sign-in


class SignInOption(BaseModel):
    customer_id: str
    name: str
    hints: list[str] = Field(description="what this customer's recent orders hold, to pick one for a demo")


class SignInOptions(BaseModel):
    customers: list[SignInOption]


class SessionRequest(BaseModel):
    customer_id: str = Field(pattern=r"^CUST-\d{5}$", examples=["CUST-00042"])


class Session(BaseModel):
    session_token: str = Field(description="hs256 jwt; send it to hivemind, which checks it")
    customer_id: str
    name: str
    expires_at: UtcDatetime


class MeAddress(BaseModel):
    label: str
    line1: str
    locality: str
    city: str
    pincode: str


class Me(BaseModel):
    customer_id: str
    name: str
    language: str
    addresses: list[MeAddress] = Field(description="the saved addresses, so hivemind can hide them in what it sends "
                                                   "to a model")


class MeResponse(Me, Evidenced):
    pass


# promotions


class Offer(BaseModel):
    code: str
    title: str
    kind: Literal["flat", "percent", "free_delivery"]
    value: int = Field(description="flat: paise off; percent: percent off the item total; free_delivery: unused")
    max_discount_paise: Paise | None
    min_cart_paise: Paise
    first_order_only: bool
    valid_from: UtcDatetime
    valid_to: UtcDatetime
    terms: str


class OfferResponse(Offer, Evidenced):
    pass


class Redemption(BaseModel):
    redemption_id: str
    code: str
    order_id: str
    status: Literal["applied", "rejected"]
    discount_paise: Paise
    reason: str | None
    at: UtcDatetime


class Redemptions(BaseModel):
    customer_id: str
    redemptions: list[Redemption]


class RedemptionsResponse(Redemptions, Evidenced):
    pass


class OfferRules(BaseModel):
    kind: Literal["flat", "percent", "free_delivery"]
    value: int
    max_discount_paise: Paise | None
    min_cart_paise: Paise
    first_order_only: bool
    valid_from: UtcDatetime
    valid_to: UtcDatetime


class OrderSnapshot(BaseModel):
    item_total_paise: Paise
    delivery_fee_paise: Paise
    placed_at: UtcDatetime
    first_order: bool


class Checkout(BaseModel):
    status: Literal["applied", "rejected"]
    discount_paise: Paise
    reason: str | None


class PromotionEvaluation(BaseModel):
    order_id: str
    code: str
    rules: OfferRules | None = Field(description="null when no offer has this code")
    order: OrderSnapshot
    eligible: bool
    due_discount_paise: Paise = Field(description="what the offer's rules give this order; 0 when not eligible")
    failed_rule: Literal["unknown_code", "not_started", "expired", "first_order_only", "min_cart",
                         "delivery_already_free"] | None
    checkout: Checkout | None = Field(description="what happened to this code at checkout; null when never tried")
    applied_discount_paise: Paise = Field(description="the discount the order really got from this code")
    difference_paise: int = Field(description="due minus applied; above 0 the customer got less than the rules give")


class PromotionEvaluationResponse(PromotionEvaluation, Evidenced):
    pass


# support: policy text


IssueType = Literal["where_is_my_order", "item_missing_or_wrong", "quality", "cancellation", "refund",
                    "payment_failed", "delivery_partner_behaviour", "offers_coupons"]


class PolicySection(BaseModel):
    policy_id: str
    version: str = Field(description="the first 8 hex characters of the sha-256 of the text")
    title: str
    body: str


class PolicyBody(BaseModel):
    issue_type: IssueType
    sections: list[PolicySection] = Field(description="the active sections for this issue type, whole")


class PolicyResponse(PolicyBody, Evidenced):
    pass


# catalog


class Product(BaseModel):
    product_id: str
    name: str = Field(description="the product's name, without its brand or pack size")
    brand: str
    category: str


class Products(BaseModel):
    products: list[Product] = Field(description="every product the business sells")


class ProductsResponse(Products, Evidenced):
    pass


# support: cases


CaseState = Literal["OPEN", "INVESTIGATING", "DECIDING", "AWAITING_CUSTOMER", "AWAITING_HUMAN", "PENDING_SYSTEM",
                    "ACTIONING", "ESCALATED", "RESOLVED", "CLOSED", "REOPENED"]


# a case is about one of the case types, or is a safety or legal message a person takes up, or a
# message support could not read because every free model's daily quota was used up
CaseIssueType = Literal["where_is_my_order", "item_missing_or_wrong", "quality", "cancellation", "refund",
                        "payment_failed", "delivery_partner_behaviour", "offers_coupons", "safety", "legal", "unread"]


class CaseOpenRequest(BaseModel):
    order_id: str | None = Field(default=None, pattern=r"^ORD-\d{6}$")
    issue_type: CaseIssueType
    reopen: bool = Field(default=False, description="with no open case about this, reopen the last resolved one (the "
                                                    "customer disputes its outcome) instead of opening a new one")


class Case(BaseModel):
    case_id: str
    customer_id: str
    order_id: str | None
    issue_type: CaseIssueType
    state: CaseState
    created_at: UtcDatetime
    updated_at: UtcDatetime


class OpenedCase(Case):
    opened: bool = Field(description="true when this call opened the case; false when it was already open")
    reopened: bool = Field(default=False, description="true when this call reopened a resolved case")
    disputes: int = Field(default=0, ge=0, description="how many times the case was reopened after it was resolved")
    ticket_id: str | None = Field(default=None, description="the case's ticket, if a person was asked to decide")
    ticket_status: str | None = None


class CaseStateRequest(BaseModel):
    state: CaseState
    reason: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]{0,59}$", examples=["reply_sent"],
                               description="why the case moves, as a short code; kept in the case's history")


# support: what the rules allow on a case, and the action gateway

Part = Annotated[str, Field(pattern=r"^(line:\d{1,3}|capture:CAP-[0-9A-Z]{6,12}|intent:PI-[0-9A-Z]{6,12}|order)$",
                            examples=["line:2"], description="what a remedy pays for: an order line, an extra "
                                                             "capture, a failed debit, or the whole order")]
ClaimStatus = Literal["corroborated", "uncorroborated", "contradicted"]
RiskBand = Literal["low", "elevated", "high"]
Verdict = Literal["sufficient", "sufficient_with_uncertainty", "insufficient_escalate"]
RefundType = Literal["refund_to_source", "wallet_credit"]


class ClaimedPart(BaseModel):
    part: Part
    status: ClaimStatus = Field(description="what the investigation concluded about this part of the claim")


class EligibilityRequest(BaseModel):
    """what the investigation concluded; every amount comes from the business's own records, never from here."""

    claims: list[ClaimedPart] = Field(default_factory=list, max_length=20)
    risk_band: RiskBand | None = Field(default=None, description="none when the case had no risk check")
    records_conflict: bool = Field(default=False, description="the records contradict each other")
    verdict: Verdict | None = Field(default=None, description="the evidence reconciler's verdict, if one ran")


class EligiblePart(BaseModel):
    part: str
    name: str | None = Field(description="the order line's name, for a line")
    outcome: Literal["remedy", "person", "nothing_owed"]
    kind: Literal["refund", "cancel"] | None
    allowed: list[RefundType] = Field(description="the ways a refund may be paid")
    max_amount_paise: Paise = Field(description="the most a remedy may be; for nothing owed, what was already paid")
    basis: Literal["proven", "benefit_of_doubt", "payment_error", "order_cancelled"] | None
    requires: Literal["auto", "human"] | None = Field(description="auto: support may do it alone")
    rule: str
    why: str
    policy_refs: list[str] = Field(description="policy_id@version of the sections that explain the rule")


class ClaimsProfile(BaseModel):
    earlier_claims: int
    delivered_orders: int
    claim_ratio: float


class DailyUsage(BaseModel):
    bod_today_paise: Paise
    auto_today_paise: Paise
    global_auto_today_paise: Paise


class Eligibility(BaseModel):
    case_id: str
    order_id: str | None
    issue_type: IssueType
    rules_version: str
    risk_band: RiskBand | None
    parts: list[EligiblePart]
    profile: ClaimsProfile
    usage: DailyUsage
    limits: dict[str, int | float]


class EligibilityResponse(Eligibility, Evidenced):
    pass


KEY_PATTERN = r"^CASE-[0-9A-F]{12}:(remedy:\d{1,2}|cancel|outcome:\d{1,6}|approval:APR-[0-9A-F]{12})$"
ApprovalId = Annotated[str, Field(pattern=r"^APR-[0-9A-F]{12}$", examples=["APR-0123456789AB"])]
CaseIdField = Annotated[str, Field(pattern=r"^CASE-[0-9A-F]{12}$", examples=["CASE-0123456789AB"])]


class ActionPart(BaseModel):
    part: Part
    amount_paise: Paise = Field(gt=0)


class RefundRequest(BaseModel):
    case_id: CaseIdField
    parts: list[ActionPart] = Field(min_length=1, max_length=20)
    eligibility: EligibilityRequest = Field(default_factory=EligibilityRequest,
                                            description="the same inputs the eligibility answer came from; the "
                                                        "gateway runs the rules again on them (not read with an "
                                                        "approval)")
    decision: dict = Field(default_factory=dict, description="hivemind's decision record for this action; the gateway "
                                                             "adds the actions and keeps it")
    approval_id: ApprovalId | None = Field(default=None, description="an executive's approval: the parts it names, at "
                                                                     "no more than it approved, on a case a person "
                                                                     "decided")


class RefundPart(BaseModel):
    part: str
    amount_paise: Paise
    basis: str


class RefundMade(BaseModel):
    refund_id: str
    case_id: str
    order_id: str
    amount_paise: Paise
    destination: Literal["source", "wallet"]
    status: str
    expected_settlement: str = Field(description="when the money reaches the customer, in words")
    parts: list[RefundPart]
    decision_record_id: str
    idempotency_key: str
    rules_version: str
    created_at: UtcDatetime
    replayed: bool = Field(description="true when this key was seen before: the stored answer, nothing done again")


class CancelRequest(BaseModel):
    case_id: CaseIdField
    eligibility: EligibilityRequest = Field(default_factory=EligibilityRequest)
    decision: dict = Field(default_factory=dict)
    approval_id: ApprovalId | None = Field(default=None, description="an executive's approval to cancel after packing "
                                                                     "started")


class RefundInCancel(BaseModel):
    refund_id: str
    order_id: str
    amount_paise: Paise
    destination: Literal["source", "wallet"]
    status: str
    expected_settlement: str
    parts: list[RefundPart]


class Cancelled(BaseModel):
    case_id: str
    order_id: str
    status: Literal["CANCELLED"]
    refund: RefundInCancel | None = Field(description="the money paid for the order, going back; none if nothing was "
                                                       "paid")
    decision_record_id: str
    idempotency_key: str
    rules_version: str
    created_at: UtcDatetime
    replayed: bool


class OutcomeRequest(BaseModel):
    case_id: CaseIdField
    outcome: Literal["to_a_person", "nothing_owed", "already_refunded", "rejected_by_person", "taken_up_by_person"]
    decision: dict = Field(default_factory=dict)


class OutcomeRecorded(BaseModel):
    case_id: str
    outcome: str
    decision_record_id: str
    idempotency_key: str
    created_at: UtcDatetime
    replayed: bool


# support: photos a customer sends with a claim

AttachmentId = Annotated[str, Field(pattern=r"^ATT-[0-9A-F]{12}$", examples=["ATT-0123456789AB"])]


class AttachmentUpload(BaseModel):
    content_type: Literal["image/jpeg", "image/png"]
    data_base64: str = Field(min_length=4, max_length=2_700_000, description="the image, base64; at most 2 MB")


class Attachment(BaseModel):
    attachment_id: str
    customer_id: str
    case_id: str | None = Field(description="the case that took the photo; none until one does")
    content_type: Literal["image/jpeg"] = Field(description="every photo is kept as a jpeg made again from its pixels")
    width: int
    height: int
    sha256: str
    uploaded_at: UtcDatetime


class AttachmentLinkRequest(BaseModel):
    attachment_ids: list[AttachmentId] = Field(min_length=1, max_length=5)


class AttachmentList(BaseModel):
    attachments: list[Attachment]


class EarlierClaims(BaseModel):
    same_customer: int = Field(ge=0, description="photos on this customer's cases about other orders that are the "
                                                 "same picture (a case about this photo's order is the same problem)")
    other_customers: int = Field(ge=0, description="photos on other customers' cases that are the same picture")


class AttachmentBody(Attachment):
    data_base64: str
    seen_on_other_claims: EarlierClaims = Field(
        description="the same picture (a near copy by its fingerprint) sent earlier with another case")


class AttachmentResponse(AttachmentBody, Evidenced):
    pass


# support: tickets and the customer care executive's console

TicketId = Annotated[str, Field(pattern=r"^TKT-[0-9A-F]{6,10}$", examples=["TKT-0123456789"])]
TicketStatus = Literal["OPEN", "INFO_REQUESTED", "APPROVED", "REJECTED", "CLOSED"]


class TicketRequest(BaseModel):
    case_id: CaseIdField
    reason: str = Field(pattern=r"^[a-z][a-z0-9_]{0,59}$", description="why a person decides, as a short code")
    summary: str = Field(min_length=1, max_length=4000, description="the handoff summary for the executive")
    handoff: dict = Field(default_factory=dict, description="the case file: what was claimed and checked, what the "
                                                            "rules allow, open questions, the suggested next step; "
                                                            "`claims` names the parts that may be approved")
    risk_explanation: str | None = Field(default=None, max_length=2000, description="for the executive only")


class Ticket(BaseModel):
    ticket_id: str
    case_id: str
    status: TicketStatus
    priority: Literal["normal", "high"]
    summary: str
    reason: str
    handoff: dict
    risk_explanation: str | None
    decision: dict | None
    decided_by: str | None
    created_at: UtcDatetime
    updated_at: UtcDatetime


class OpenedTicket(Ticket):
    opened: bool = Field(description="true when this call opened the ticket; false when it updated or reopened it")


class TicketWords(BaseModel):
    instead_of: str = Field(min_length=1, max_length=4000, description="the summary the ticket has now; a ticket "
                                                                       "that has another one keeps it")
    summary: str = Field(min_length=1, max_length=4000)
    risk_explanation: str | None = Field(default=None, max_length=2000, description="for the executive only")


class TicketEventRequest(BaseModel):
    type: Literal["customer_followup", "customer_answer", "action_refused", "closed"]
    text: str | None = Field(default=None, max_length=2000, description="the customer's words, personal data as "
                                                                        "tokens")
    detail: str | None = Field(default=None, max_length=500)


class Executive(BaseModel):
    executive_id: str
    name: str


class ExecutiveList(BaseModel):
    executives: list[Executive]


class ConsoleSessionRequest(BaseModel):
    executive_id: str = Field(pattern=r"^EXEC-\d{2}$")


class ConsoleSession(BaseModel):
    console_token: str
    executive_id: str
    name: str
    expires_at: UtcDatetime


class TicketRow(BaseModel):
    ticket_id: str
    case_id: str
    status: TicketStatus
    priority: str
    reason: str
    issue_type: str
    order_id: str | None
    customer_id: str
    customer_name: str
    created_at: UtcDatetime
    updated_at: UtcDatetime


class TicketList(BaseModel):
    tickets: list[TicketRow]


class Claimable(BaseModel):
    part: str
    name: str
    max_amount_paise: Paise = Field(description="the most the business's records allow for this part")


class TicketEvent(BaseModel):
    type: str
    payload: dict
    at: UtcDatetime
    by_whom: str


class TicketCase(BaseModel):
    case_id: str
    customer_id: str
    customer_name: str
    order_id: str | None
    issue_type: str
    state: str
    created_at: UtcDatetime
    updated_at: UtcDatetime


class DecisionRecordRow(BaseModel):
    decision_record_id: str
    route: str | None
    route_why: list | None
    actions: list | None
    created_at: UtcDatetime


class TicketView(Ticket):
    case: TicketCase
    events: list[TicketEvent]
    decision_records: list[DecisionRecordRow]
    claimable: list[Claimable] = Field(description="what may be approved now (an open ticket only)")
    can_cancel: bool = Field(description="a cancellation case whose order the business would still cancel")


class DecisionPart(BaseModel):
    part: Part
    amount_paise: Paise = Field(gt=0)


class TicketDecisionRequest(BaseModel):
    decision: Literal["approve", "reject", "ask"]
    way: Literal["refund_to_source", "wallet_credit", "cancel", "none"] | None = Field(
        default=None, description="approve: pay to the card, to the wallet, cancel the order, or take it up with "
                                  "nothing paid")
    parts: list[DecisionPart] = Field(default_factory=list, max_length=20)
    reason: str | None = Field(default=None, description="reject: records_show_it_arrived, records_show_no_fault, "
                                                         "already_put_right, cannot_be_confirmed, or "
                                                         "too_late_to_cancel for a cancellation")
    question: str | None = Field(default=None, max_length=300, description="ask: the question for the customer")


class OutboxEvent(BaseModel):
    seq: int
    id: str
    type: str
    subject: str | None
    time: UtcDatetime
    data: dict


class EventList(BaseModel):
    events: list[OutboxEvent]
