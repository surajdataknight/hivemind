"""each issue of the message: its order, items and coupon (or the question it needs), then its case."""

from hivemind_agents import conversation, replies
from hivemind_agents.backend_client import ActionRefused, BackendClient
from hivemind_agents.capabilities import case_manager, order_status, planner, triage
from hivemind_agents.capabilities.checking import at
from hivemind_agents.contracts import WITH_A_PERSON, CaseRef, Issue, Reply, RunState
from hivemind_agents.nodes.run import (answer_the_person, case_of, chat_of, claim_words, issue_of, question_of, Run,
                                       RunContext, words_for_ticket)
from hivemind_agents.tracing import set_output


def _question(result: triage.Triage, issue: Issue, backend: BackendClient) -> Reply:
    """the question an issue waits on. its pending record keeps the issue and the question's own words, so an
    answer that is not clean gets the same question again."""
    if result.ask == "order":
        now = at(backend.clock()["now"])
        text = replies.order_not_found(result.unknown_order) if result.unknown_order else replies.which_order()
        pending = {"asks": "order", "case_type": issue.case_type, "coupon_code": issue.coupon_code, "queue": [],
                   "question": text, **claim_words(issue)}
        chips = replies.order_chips(issue.case_type, result.choices, now, issue.coupon_code)
        return Reply(kind="ask_order", text=text, chips=chips, meta={"pending": pending})
    if result.ask == "items":  # with items that need no question, it asks only of the unclear words, and keeps those
        text = (replies.which_item_by(issue.case_type, issue.order, result.unclear) if result.keep
                else replies.which_item(issue.case_type, issue.order))
        pending = {"asks": "items", "case_type": issue.case_type, "order_id": issue.order_id,
                   "coupon_code": issue.coupon_code, "lines": result.lines, "brands": result.brands, "queue": [],
                   "question": text, "keep": result.keep, **claim_words(issue)}
        chips = replies.item_chips(issue.case_type, issue.order, result.lines[:triage.MAX_ITEM_CHIPS])
        return Reply(kind="ask_items", text=text, chips=chips, meta={"pending": pending})
    if result.ask == "photo":  # asked once: the answer, or going on without one, carries photo_asked
        text = replies.ask_photo(issue.case_type, issue.order)
        pending = {"asks": "photo", "case_type": issue.case_type, "order_id": issue.order_id,
                   "coupon_code": issue.coupon_code, "queue": [], "question": text,
                   **claim_words(issue.model_copy(update={"photo_asked": True}))}
        return Reply(kind="ask_photo", text=text, chips=replies.photo_chips(issue.case_type, issue.order),
                     meta={"pending": pending})
    if result.ask == "cancel":
        text = replies.ask_cancel(issue.order)
        pending = {"asks": "cancel", "case_type": issue.case_type, "order_id": issue.order_id, "queue": [],
                   "question": text, **claim_words(issue)}
        return Reply(kind="ask_cancel", text=text, chips=replies.cancel_chips(issue.order),
                     meta={"pending": pending})
    text = replies.which_coupon(issue.order)
    pending = {"asks": "coupon_code", "case_type": issue.case_type, "order_id": issue.order_id, "queue": [],
               "question": text, **claim_words(issue)}
    return Reply(kind="ask_coupon_code", text=text, meta={"pending": pending})


def triage_node(state: RunState, runtime: Run) -> dict:
    """takes the next issue and settles its order (and coupon). an issue that needs a question waits for it; the
    same problem twice in one message is worked once. one this chat worked before is linked to its case, and keeps
    the flag of an earlier message about it that tried to give the system orders."""
    ctx, chat = runtime.context, chat_of(state)
    issue, rest = state["todo"][0], state["todo"][1:]
    update: dict = {"todo": rest, "issue": None, "claimed": [], "case": None, "finding": None, "policy": None,
                    "piece": None, "fact_sheet": None, "decision": None, "unconfirmed": None, "acted": None}
    with ctx.tracer.capability("triage") as span:
        result = triage.triage(issue, state["recent_orders"], ctx.backend, chat)
        issue = result.issue
        flag = conversation.flagged(chat, issue)
        if flag and issue.injection_suspect is None:
            issue = issue.model_copy(update={"injection_suspect": flag})
        span.set_attribute("hivemind.case_type", issue.case_type)
        if result.no_orders:
            if not any(p.kind == "no_orders" for p in state.get("pieces", [])):
                update["pieces"] = [Reply(kind="no_orders", text=replies.NO_ORDERS)]
            return update
        if result.ask:
            ask = state.get("ask")
            if ask is None:
                update["ask"] = _question(result, issue, ctx.backend)
            else:  # one question at a time: this issue waits in the first one
                ask = ask.model_copy(deep=True)
                ask.meta["pending"]["queue"].append(issue.model_dump())
                update["ask"] = ask
            ctx.photos.update(dict.fromkeys(issue.photo_ids, "asked"))
            span.set_attribute("hivemind.triage.asks", result.ask)
            return update
        key = f"{issue.case_type}:{issue.order_id}"
        before = conversation.linked(chat, issue, result.claimed)
        if issue.wants in ("update", "why") and issue.follows:
            key += f":{issue.wants}"
        elif conversation.is_another(chat, issue, result.claimed):
            issue = issue.model_copy(update={"another": True, "follows": None})
            key += ":another"
        elif before is not None:
            issue = issue.model_copy(update={"follows": before.case_id})
        if key in state.get("seen", []):
            span.set_attribute("hivemind.triage.same_as_before", True)
            return update
        set_output(span, issue.model_dump())
        if result.not_on_order:
            span.set_attribute("hivemind.triage.not_on_order", len(result.not_on_order))
            update["not_on_order"] = state.get("not_on_order", []) + [
                {"order_id": issue.order_id, "items": result.not_on_order}]
        return {**update, "issue": issue, "claimed": result.claimed, "seen": state.get("seen", []) + [key]}


def after_triage(state: RunState) -> str:
    if state.get("issue") is not None:
        return "case_manager"
    return "triage" if state.get("todo") else "reply"


def _add_to_ticket(state: RunState, ctx: RunContext, span, case_id: str, ticket_id: str | None) -> str:
    """what the customer says now goes to the person deciding; the reply says so."""
    if ticket_id:
        try:
            ctx.backend.ticket_event(ticket_id, {"type": "customer_followup",
                                                 "text": words_for_ticket(state, ctx, case_id)})
            return replies.STILL_WITH_PERSON
        except ActionRefused as exc:
            span.set_attribute("hivemind.ticket.refused", exc.detail[:200])
    return replies.ALREADY_WITH_PERSON


def _how_it_stands(state: RunState, ctx: RunContext, span) -> dict | None:
    """the answer to "any update?" or "why?" about a case this chat worked, when nothing needs to be looked at again:
    what was done, or the message added to the ticket of the person who has it. none: the case is read again (where is
    my order, a coupon, an action not confirmed yet, a case whose ticket this chat does not know)."""
    issue = issue_of(state)
    known = conversation.by_case(chat_of(state), issue.follows) if issue.wants in ("update", "why") else None
    if known is None or known.stands in ("answered", "pending") or (
            known.stands == "with_a_person" and not known.ticket_id):
        return None
    case = CaseRef(case_id=known.case_id, case_type=known.case_type, order_id=known.order_id, opened=False,
                   state="AWAITING_HUMAN" if known.stands == "with_a_person" else "RESOLVED",
                   ticket_id=known.ticket_id)
    span.set_attribute("hivemind.case_id", case.case_id)
    if known.stands == "with_a_person":
        return {"case": case, "piece": Reply(kind="already_with_person",
                                             text=_add_to_ticket(state, ctx, span, case.case_id, known.ticket_id))}
    meta: dict = {"stands": known.stands}
    if known.stands == "refunded" and issue.wants == "why":
        text = replies.refund_because(known.order_id, known.amount_paise or 0, known.reason)
    elif known.stands == "refunded":
        text = replies.refund_stands(known.order_id, known.amount_paise or 0, known.paid_to, known.settled)
    elif known.stands == "refused_by_a_person":
        text = replies.refusal_stands(known.case_type, known.order_id, known.reason)
    elif known.stands == "taken_up":
        text = replies.taken_up(known.case_type)
    elif known.case_type == "cancellation":
        text, meta["facts"] = order_status.order_status(known.order, ctx.backend)
    elif known.stands == "already_refunded":
        text = replies.already_refunded(known.order, known.amount_paise or 0)
    else:
        text = replies.nothing_owed_payment(known.order)
    return {"case": case, "piece": Reply(kind="how_it_stands", text=text, meta=meta)}


def _asked_meanwhile(state: RunState, ctx: RunContext, span, case: CaseRef) -> dict:
    """a person asked the customer about this case in a chat they have left: the question is asked here, and what they
    say now joins the ticket. when that chat is gone, what they say now is the answer."""
    asked = ctx.cases.asked_by_person(case.case_id)
    if asked is not None:
        _add_to_ticket(state, ctx, span, case.case_id, case.ticket_id)
        return {"case": case, "piece": Reply(kind="person_asks", text=question_of(asked), meta={"pending": asked})}
    assert case.ticket_id is not None  # a person asked through it
    answer_the_person(state, ctx, span, case.case_id, case.ticket_id, "AWAITING_HUMAN")
    return {"case": case.model_copy(update={"state": "AWAITING_HUMAN"}),
            "piece": Reply(kind="already_with_person", text=replies.STILL_WITH_PERSON)}


def case_manager_node(state: RunState, runtime: Run) -> dict:
    ctx = runtime.context
    with ctx.tracer.capability("case_manager") as span:
        told = _how_it_stands(state, ctx, span)
        if told is not None:
            return told
        case = case_manager.open_case(issue_of(state), ctx.backend, again=ctx.again)
        span.set_attribute("hivemind.case_id", case.case_id)
        span.set_attribute("hivemind.case.opened", case.opened)
        span.set_attribute("hivemind.case.disputes", case.disputes)
        if case.state == "AWAITING_CUSTOMER" and case.ticket_id:
            return _asked_meanwhile(state, ctx, span, case)
        if case.state in WITH_A_PERSON:
            return {"case": case, "piece": Reply(kind="already_with_person", text=_add_to_ticket(
                state, ctx, span, case.case_id, case.ticket_id))}
        issue = issue_of(state)
        lease = None if case_manager.in_hand(case) else ctx.cases.acquire(case.case_id)
        if lease is None:
            span.set_attribute("hivemind.case.busy", True)
            ctx.photos.update(dict.fromkeys(issue.photo_ids, "later"))
            return {"case": case, "piece": Reply(kind="case_busy", text=replies.CASE_BUSY)}
        span.set_attribute("hivemind.case.fence", lease.fence)
        if case_manager.second_dispute(case):
            return {"case": case, "piece": Reply(kind="waiting_for_person",
                                                 text=replies.with_a_person(case.case_type),
                                                 case_state="AWAITING_HUMAN", meta={"disputes": case.disputes})}
        if issue.photo_ids:
            ctx.photos.update(dict.fromkeys(issue.photo_ids, "refused"))
            issue = case_manager.link_photos(case, issue, ctx.backend)
            ctx.photos.update(dict.fromkeys(issue.photo_ids, "looked_at"))
            span.set_attribute("hivemind.case.photos", len(issue.photo_ids))
        elif case.disputes:  # looked at again: the photos the customer sent for this case still show what they show
            issue = issue.model_copy(update={"photo_ids": case_manager.photos_before(case.case_id, ctx.cases)})
        return {"case": case_manager.start(case, ctx.backend), "issue": issue}


def after_case_manager(state: RunState) -> str:
    if state.get("piece") is not None:
        return "close_case"
    case_type = case_of(state).case_type
    if case_type == "where_is_my_order":
        return "order_status"
    if case_type == "offers_coupons":
        return "promotions_investigator"
    if case_type in planner.CHECKS:
        return "plan"
    if case_type == "cancellation":  # the short path: the order's state decides, no check and no model
        return "decide"
    return "waiting_for_person"
