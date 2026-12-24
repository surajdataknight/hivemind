"""the typed contracts between capabilities. nothing passes from one capability to the next except these."""

from collections.abc import Iterable
from datetime import datetime
from typing import Annotated, Any, Literal, TypedDict
from uuid import uuid4

from pydantic import BaseModel, Field

CaseType = Literal["where_is_my_order", "item_missing_or_wrong", "quality", "cancellation", "refund",
                   "payment_failed", "delivery_partner_behaviour", "offers_coupons"]
Scope = Literal["in_scope", "out_of_scope", "safety", "legal", "small_talk"]
ITEM_CLAIMS = ("item_missing_or_wrong", "quality")  # the claims about particular items, made line by line
WITH_A_PERSON = ("AWAITING_HUMAN", "ESCALATED")  # case states: a person decides next; hivemind does not touch it
LIVE = ("PLACED", "CONFIRMED", "PACKING", "PACKED", "OUT_FOR_DELIVERY")  # order states: not yet delivered
MAX_PHOTOS = 3  # with one message, and so on one problem


def photo_list(*groups: Iterable[str]) -> list[str]:
    """the photos of the groups, first seen first, each once, at most MAX_PHOTOS."""
    return list(dict.fromkeys(photo for group in groups for photo in group))[:MAX_PHOTOS]



# the customer's session


class Identity(BaseModel):
    """who the chat belongs to. the case token itself is not in here; the backend client holds it."""

    customer_id: str
    session_id: str
    scopes: list[str]


# the cleaned message


class GuardResult(BaseModel):
    sanitised_text: str = Field(description="the message with personal data replaced by tokens such as <PHONE_1>")
    flags: list[Literal["contains_payment_credential"]] = []
    pii_found: dict[str, int] = Field(default_factory=dict, description="how many of each kind were replaced")


# what the message asks


class Issue(BaseModel):
    case_type: CaseType
    order_id: str | None = None
    items_mentioned: list[str] = []
    claimed_amount_paise: int | None = None
    coupon_code: str | None = None
    latest_order: bool = Field(default=False, description="the customer said their last order, with no order id")
    order_day: str | None = Field(default=None, description="the day the customer named the order by, with no order "
                                                            "id: today, yesterday, day_before_yesterday, a weekday, "
                                                            "or a date (YYYY-MM-DD); triage picks the order")
    money_to: Literal["card_or_bank", "wallet"] | None = Field(
        default=None, description="where the customer asked for money owed to go; None: they did not say")
    wrong_item: bool = Field(default=False, description="a different item came instead of one ordered (an "
                                                        "item_missing_or_wrong issue)")
    photo_ids: list[str] = Field(default_factory=list, max_length=MAX_PHOTOS,
                                 description="the photos the customer sent for this problem (the business's ids)")
    photo_asked: bool = Field(default=False, description="we asked once for a photo; never again for this problem")
    injection_suspect: str | None = Field(
        default=None, description="the injection check's label when a message about this problem tried to give the "
                                  "system orders (capabilities/injection_check.py); its case then goes to a person")
    all_items: bool = Field(default=False, description="the customer said it is every item of the order; triage names "
                                                       "the lines")
    follows: str | None = Field(default=None, description="the case this is about, when it is a problem of this chat "
                                                          "already worked")
    wants: Literal["none", "update", "why", "disagrees", "adds"] = Field(
        default="none", description="what the customer wants about a problem of this chat; none: a new problem, or "
                                    "the answer to our question")
    to_confirm: bool = Field(default=False, description="a cancellation the customer's own words do not ask for: "
                                                        "they are asked before anything is cancelled")
    another: bool = Field(default=False, description="a new claim on an order with a claim of this kind in this chat: "
                                                     "other items, so a case of its own")
    other_than: str | None = Field(default=None, description="the order this is not about: we asked whether to cancel "
                                                             "it, and the customer said another one, with no id")

    @property
    def order(self) -> str:
        """its order, once it is known: triage asks for it before a case is opened."""
        assert self.order_id is not None
        return self.order_id


class Problem(BaseModel):
    """one problem a chat is about, as code recorded it: ids, codes, amounts and the order's own line names, never a
    sentence of the customer's or a model's."""

    case_type: CaseType | Literal["safety", "legal"]
    order_id: str | None = None
    items: list[str] = Field(default=[], description="the order lines claimed, by name")
    coupon_code: str | None = None
    case_id: str | None = Field(default=None, description="none: dropped before a case was opened")
    ticket_id: str | None = None
    stands: Literal["answered", "refunded", "cancelled", "nothing_owed", "already_refunded", "with_a_person",
                    "refused_by_a_person", "taken_up", "pending", "dropped"]
    amount_paise: int | None = None
    paid_to: Literal["source", "wallet"] | None = None
    settled: bool = Field(default=False, description="the bank has completed the refund")
    reason: str | None = Field(default=None, description="why it was paid (the rules' basis, or person) or refused "
                                                         "(the person's reason code)")
    late_min: int | None = Field(default=None, description="what the customer was told about a late order: how late")
    late_cause: Literal["store", "delivery"] | None = None
    wrong_item: bool = False
    photo_asked: bool = False
    injection_suspect: str | None = None

    @property
    def order(self) -> str:
        """its order, once it is known: triage asks for it before a case is opened."""
        assert self.order_id is not None
        return self.order_id


class ChatState(BaseModel):
    """what a chat is about: its problems, the one talked about last first (conversation.py). kept with each reply,
    beside the open question."""

    problems: list[Problem] = []
    photos: list[str] = Field(default=[], description="the photos sent before the customer said what they are about "
                                                      "(the business's ids); the next problem they can be for has them")


class IntakeV1(BaseModel):
    scope: Scope
    issues: list[Issue] = []
    sentiment: Literal["negative", "neutral", "positive"] = "neutral"
    urgency: Literal["low", "normal", "high"] = "normal"
    language: str = "en"
    needs_clarification: bool = False
    source: Literal["button", "rule", "llm"] = Field(description="what read the message: a button, a rule, the model")
    ask_again: bool = Field(default=False, description="the message is about our question and does not answer it: "
                                                       "the question is asked again")
    still_waiting: bool = Field(default=False, description="this message gets a fixed reply and leaves our question "
                                                           "unanswered: the question follows it")
    stopped: bool = Field(default=False, description="the customer wants to leave a problem")
    dropped: list[Issue] = Field(default=[], description="the problems waiting on our question that were left")
    also: Literal["out_of_scope", "clarify", "english_only"] | None = Field(
        default=None, description="what the customer is told about words beside the answer to our question that no "
                                  "problem was read from")
    to_person: Literal["answer", "aside"] | None = Field(
        default=None, description="read while a person's question waits for the customer: these words answer it, or "
                                  "say something else and leave it open")


class IntentHint(BaseModel):
    """what a button in the chat screen already knows, so no model has to read it."""

    case_type: CaseType
    order_id: str | None = Field(default=None, pattern=r"^ORD-\d{6}$")
    coupon_code: str | None = Field(default=None, pattern=r"^[A-Z0-9]{3,20}$")
    items: list[Annotated[str, Field(min_length=1, max_length=120)]] = Field(
        default_factory=list, max_length=10, description="the order lines a 'which item?' button names")


class Turn(BaseModel):
    role: Literal["customer", "assistant"]
    text: str


class OrderRef(BaseModel):
    order_id: str
    status: str
    placed_at: datetime
    delivered_at: datetime | None = None


# the case


class CaseRef(BaseModel):
    case_id: str
    case_type: CaseType
    order_id: str | None
    state: str
    opened: bool
    disputes: int = Field(default=0, description="how many times the customer reopened this case after it was "
                                                 "resolved (the second goes to a person)")
    ticket_id: str | None = Field(default=None, description="the case's ticket, once a person was asked to decide")
    ticket_status: str | None = Field(default=None, description="APPROVED or REJECTED while a person's decision is "
                                                                "carried out")
    at: str | None = Field(default=None, description="the business's time when this case was last opened or moved: "
                                                     "today, for whoever judges its dates")
    was_acting: bool = Field(default=False, description="an earlier run was acting on it (cut off, or the business "
                                                        "did not answer): its action may already be done")

    @property
    def order(self) -> str:
        """its order, once it is known: triage asks for it before a case is opened."""
        assert self.order_id is not None
        return self.order_id


class Lease(BaseModel):
    """this run's hold on a case: one run per case. a write carries the fencing number; once another run has taken
    the case over, the number is old and the write is refused."""

    case_id: str
    holder: str
    fence: int


# the case board


class Finding(BaseModel):
    """one fact an investigator found, tied to the reads that prove it (the result envelope)."""

    finding_id: str = Field(default_factory=lambda: "f_" + uuid4().hex[:16])
    case_id: str
    task_id: str
    capability: str
    type: str = Field(pattern=r"^[a-z_]+\.[a-z_]+$", examples=["delivery.pod_mismatch"])
    claim: str = Field(min_length=1)
    evidence_refs: list[str] = Field(min_length=1, description="evidence ids of reads made in this case")
    confidence: Literal["low", "medium", "high"]
    confidence_basis: str | None = None
    facts: dict[str, Any] = Field(default_factory=dict, description="the values the claim rests on, as the read "
                                                                    "returned them (never a model's words)")


# coupons


class PromotionFinding(BaseModel):
    """what the promotion engine says about one coupon on one order."""

    order_id: str
    code: str
    outcome: Literal["unknown_code", "not_eligible", "not_entered", "applied", "applied_too_little",
                     "wrongly_rejected"]
    failed_rule: str | None = None
    item_total_paise: int
    min_cart_paise: int | None = None
    due_discount_paise: int
    applied_discount_paise: int
    difference_paise: int
    offer_kind: str | None = None
    offer_value: int | None = None
    max_discount_paise: int | None = None
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    placed_at: datetime
    checkout_status: str | None = None
    checkout_reason: str | None = None
    evidence_refs: list[str]

    @property
    def owed(self) -> bool:
        return self.outcome in ("applied_too_little", "wrongly_rejected")


# the policy's text


class PolicySection(BaseModel):
    policy_id: str
    version: str
    title: str
    text: str
    evidence_ref: str

    @property
    def ref(self) -> str:
        return f"{self.policy_id}@{self.version}"


# the plan, its checks, and what each check did


class Task(BaseModel):
    """one check of a case's plan. it runs once, after the checks it waits for."""

    task_id: str
    capability: str
    params: dict[str, str]
    depends_on: list[str] = []


class Plan(BaseModel):
    """the checks one case gets, or why they cannot all run (then none does, and the case waits for a person)."""

    tasks: list[Task] = []
    missing: list[str] = Field(default_factory=list, description="the checks that cannot run, each with its reason")

    @property
    def runnable(self) -> bool:
        return not self.missing


class TaskOutcome(BaseModel):
    """what became of one check: done (with its findings), error, timeout (no answer within its time), blocked (a
    check it needs did not finish) or not_run (the case ran out of its budget). none is dropped silently."""

    task_id: str
    status: Literal["done", "error", "timeout", "blocked", "not_run"]
    findings: list[Finding] = []
    error: str | None = None
    attempts: int = 0
    posted: bool = False


# the fact sheet


class FactSheet(BaseModel):
    """what the evidence reconciler makes of the case board: the facts, each with the findings and the proof behind
    it, the status of each part of the claim, contradictions, gaps, and its verdict. the deciding steps read only
    this."""

    case_id: str
    verdict: Literal["sufficient", "sufficient_with_uncertainty", "insufficient_escalate"]
    facts: list[dict[str, Any]] = []           # statement, finding_ids, evidence_refs
    claims: list[dict[str, Any]] = []          # about, sku, status, finding_ids
    contradictions: list[dict[str, Any]] = []  # finding_ids (two), why: records that disagree (a person looks)
    settled: list[dict[str, Any]] = []         # finding_ids, why, rule, kept: settled by the who-wins rules
    gaps: list[str] = []
    cross_checks: list[dict[str, Any]] = []    # what the findings say together, one row per signal
    note: str = ""                             # why a person has to look


# replies


class Chip(BaseModel):
    """a button under a reply; pressing it sends `text` with this intent."""

    label: str
    text: str
    intent: IntentHint


class Reply(BaseModel):
    kind: str = Field(description="which reply this is, e.g. order_status, coupon_explained, out_of_scope")
    text: str = Field(description="as stored: tokens stand in for personal data")
    chips: list[Chip] = []
    case_id: str | None = None
    case_state: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


# deciding and acting

RefundType = Literal["refund_to_source", "wallet_credit"]


class ProposedPart(BaseModel):
    part: str
    name: str | None = None
    amount_paise: int = Field(gt=0)
    basis: str


class Proposal(BaseModel):
    """how the remedies the rules allow are paid, and what to tell the customer. the amounts are the rules'."""

    kind: Literal["refund", "cancel"]
    destination: RefundType
    parts: list[ProposedPart] = []
    total_paise: int = 0
    rationale_summary: str = ""
    explanation_points: list[str] = []
    source: Literal["asked", "default", "no_choice"] = Field(
        description="asked: the way the customer asked for; default: they did not say, so back where the money came "
                    "from; no_choice: one way allowed")
    note: str = ""


class ReviewRound(BaseModel):
    """one answer of the independent reviewer, as the fences read it."""

    verdict: Literal["approve", "revise", "escalate", "no_answer"]
    reasons: list[dict[str, str]] = []   # kind, about (R1.. a part, P1.. a point), why
    fallback: bool = False               # the job's fallback model answered
    note: str = ""                       # why there was no answer


class Review(BaseModel):
    """why the case was reviewed, each round, and what came of it. the reviewer never pays less on its own: a
    reason against a part or an amount sends the case to a person; it can only strike an untrue point of the
    explanation, and then looks once more (one revise round, then a person)."""

    gate: list[str] = []
    rounds: list[ReviewRound] = []
    outcome: Literal["approved", "revised_then_approved", "to_a_person"]
    why: str = ""
    struck_points: list[str] = []


class Decision(BaseModel):
    """what the rules allow, how the case goes, when support may act alone the proposal, and on a
    case the reviewer checks, its review. route review is the step between: decided once the review is in."""

    route: Literal["auto", "review", "person", "nothing_owed", "already_refunded"]
    why: list[str] = []
    inputs: dict[str, Any] = Field(default_factory=dict, description="what was sent to the rules")
    eligibility: dict[str, Any] = Field(default_factory=dict, description="the rules' answer, as read")
    proposal: Proposal | None = None
    review: Review | None = None


def add_to_boards(left: dict[str, list[Finding]] | None,
                  right: dict[str, list[Finding]] | None) -> dict[str, list[Finding]]:
    """the case board's reducer: findings are only ever added, one list per case, each finding once
    (a typed state channel with an append-only reducer)."""
    boards = {case_id: list(findings) for case_id, findings in (left or {}).items()}
    for case_id, findings in (right or {}).items():
        board = boards.setdefault(case_id, [])
        known = {f.finding_id for f in board}
        board.extend(f for f in findings if f.finding_id not in known)
    return boards


def concat(left: list | None, right: list | None) -> list:
    return (left or []) + (right or [])


def add_outcomes(left: dict[str, TaskOutcome] | None, right: dict[str, TaskOutcome] | None) -> dict[str, TaskOutcome]:
    """one outcome per check, keyed by case and check id; a later write of the same key replaces the earlier one."""
    return {**(left or {}), **(right or {})}


class RunState(TypedDict, total=False):
    """the state of one run of the case graph: one customer message in, one reply out. a message can hold several
    issues; each gets its own case and adds its piece to the reply."""

    conversation_id: str
    identity: Identity
    raw_text: str
    hint: IntentHint | None
    photos: list[str]                 # the photos sent with the message (the business's ids)
    history: list[Turn]
    pending: dict[str, Any] | None
    pending_chips: list[dict]         # the buttons that came with our open question, shown again when it is re-asked
    chat: ChatState                   # what the chat is about, from before this message
    guard: GuardResult
    recent_orders: list[OrderRef]
    intake: IntakeV1
    unread: bool                      # no model could read the message: every free model's daily quota is used up
    todo: list[Issue]                 # issues not worked yet, in the order the customer wrote them
    seen: list[str]                   # case type and order of each issue worked in this run
    ask: Reply | None                 # the one question this reply ends with; later issues that need one wait in it
    # the issue being worked, cleared before the next one
    issue: Issue | None
    claimed: list[str]                # the order lines its items name
    not_on_order: list[dict]          # items named beside lines of an order that are not on it: order_id, items
    case: CaseRef | None
    finding: PromotionFinding | None
    policy: list[PolicySection] | None
    piece: Reply | None
    plan: Plan | None                 # the plan of the case being worked
    plan_started: float | None        # when the plan started, on the monotonic clock: the case's time budget
    plan_usage: tuple[int, int] | None  # model calls and tokens used before the plan: its model budget starts there
    fact_sheet: FactSheet | None      # the reconciler's sheet for the case being worked
    decision: Decision | None         # what the rules allow and how the case goes
    unconfirmed: dict | None          # the action the business did not confirm (operation, key, body, parts)
    acted: dict | None                # the action the business answered (operation, key, body, parts, made)
    # what the run adds up
    pieces: Annotated[list[Reply], concat]
    worked: Annotated[list[Problem], concat]  # the chat's problems this run worked or left, in order
    boards: Annotated[dict[str, list[Finding]], add_to_boards]
    outcomes: Annotated[dict[str, TaskOutcome], add_outcomes]   # keys: "<case id>/<check id>"
    # cases this run handed to a person: the chat service opens their tickets once the run is done (ticket_graph),
    # outside this graph, so a paused case never pauses the chat's own run
    handovers: Annotated[list[dict], concat]
    reply: Reply
