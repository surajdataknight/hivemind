"""a safety or legal message, and one no model could read: a case of its own, straight to a person."""

from hivemind_agents import replies
from hivemind_agents.backend_client import ActionRefused, BackendError
from hivemind_agents.capabilities import case_manager, escalation, intake
from hivemind_agents.contracts import Problem, Reply, RunState
from hivemind_agents.nodes.run import answer_the_person, claim_words, pending_of, Run, then_ask, words_for_ticket


NO_TICKET = {"safety": replies.SAFETY_NO_TICKET, "legal": replies.LEGAL_NO_TICKET, "unread": replies.UNREAD_NO_TICKET}
TO_A_PERSON = {"safety": replies.SAFETY, "legal": replies.LEGAL, "unread": replies.UNREAD}


def to_a_person_at_once(state: RunState, runtime: Run, scope: str) -> dict:
    """a safety or legal message (high priority), or one no model could read: a case of its own, straight to a
    person with a ticket; the customer's words go with it. when the business cannot open it, the customer is
    pointed to the app's help. a question of ours stays open: it is not put under a safety or legal reply, and
    follows one about a message no model could read (its buttons need none). a photo that answers it stays with it, and
    so does an answer in words."""
    runtime.context.photos.update(dict.fromkeys(_answer_photos(state), "asked"))
    return _with_open_question(state, _case_for_a_person(state, runtime, scope), follows=scope == "unread")


def _answer_photos(state: RunState) -> list[str]:
    """the photos that answer our open question, when it asked for one."""
    pending = state.get("pending") or {}
    return pending.get("photo_ids") or [] if pending.get("asks") == "photo" else []


def _with_open_question(state: RunState, update: dict, follows: bool) -> dict:
    if not state.get("pending"):
        return update
    reply, sent = update["reply"], _answer_photos(state)
    ours = pending_of(state)
    pending: dict | None = ours
    given = intake.answer_in(ours, state["guard"].sanitised_text) if ours.get("asks") != "photo" else None
    if given is not None:
        pending = _for_next(given)
        if pending is None:  # they said no, and nothing else waits
            return update
        text = reply.text
        if given["asks"] != "next" and not given.get("left"):
            text += replies.PART_BREAK + replies.ANSWER_KEPT
        elif follows or given.get("left"):
            text += replies.PART_BREAK + replies.GO_ON
        return {**update, "reply": reply.model_copy(update={"text": text, "meta": {**reply.meta, "pending": pending}})}
    if follows and not sent:
        return {**update, "reply": then_ask(reply, {"pending": pending, "chips": state.get("pending_chips")})}
    text = reply.text
    if sent and (follows or state.get("photos")):  # the question has its photo: its problem waits for the next message
        text += replies.PART_BREAK + replies.photo_kept_for_later(len(sent))
    return {**update, "reply": reply.model_copy(update={"text": text, "meta": {**reply.meta, "pending": pending}})}


def _for_next(given: dict) -> dict | None:
    """the problem our question was about, with its answer, and those waiting behind it, to go on with the customer's
    next message; none when nothing is left to go on with."""
    waits = intake.unanswered(given)[1 if given.get("left") else 0:]
    if not waits:
        return None
    first, *rest = waits
    return {"asks": "next", "case_type": first.case_type, "order_id": first.order_id, "coupon_code": first.coupon_code,
            "queue": [issue.model_dump() for issue in rest], "question": replies.GO_ON, **claim_words(first)}


def _case_for_a_person(state: RunState, runtime: Run, scope: str) -> dict:
    ctx = runtime.context
    with ctx.tracer.capability("escalation_ticketing") as span:
        span.set_attribute("hivemind.reply.kind", scope)
        try:
            row = ctx.backend.open_case(scope, None)
            asked = row["state"] == "AWAITING_CUSTOMER" and bool(row.get("ticket_id"))  # in a chat they have left
            if asked:  # they hear this at once, whatever they asked
                answer_the_person(state, ctx, span, row["case_id"], row["ticket_id"], "ESCALATED")
            if asked or row["state"] in case_manager.WITH_A_PERSON:  # the message joins the case's ticket
                if row.get("ticket_id") and not asked:
                    ctx.backend.ticket_event(row["ticket_id"], {"type": "customer_followup",
                                                                "text": words_for_ticket(state, ctx, row["case_id"])})
                return {"reply": Reply(kind=scope, text=replies.STILL_WITH_PERSON, case_id=row["case_id"],
                                       case_state="ESCALATED" if asked else row["state"]),
                        "worked": _noted(scope, row)}
            words = words_for_ticket(state, ctx, row["case_id"])
            identity = state["identity"]
            handover = {"case_id": row["case_id"], "case_type": scope, "order_id": None,
                        "conversation_id": state["conversation_id"], "customer_id": identity.customer_id,
                        "session_id": identity.session_id, "person_state": "ESCALATED", "reason": scope,
                        "case_file": escalation.special(row["case_id"], scope, scope, words), "risk": None}
            if ctx.hand_over is not None:
                ctx.hand_over(handover)
            ctx.backend.move_case(row["case_id"], "ESCALATED", scope)
        except (BackendError, ActionRefused) as exc:
            span.set_attribute("hivemind.ticket.refused", str(exc)[:200])
            return {"reply": Reply(kind=scope, text=NO_TICKET[scope])}
        span.set_attribute("hivemind.case_id", row["case_id"])
        return {"reply": Reply(kind=scope, text=TO_A_PERSON[scope], case_id=row["case_id"], case_state="ESCALATED"),
                "handovers": [handover], "worked": _noted(scope, row)}


def _noted(scope: str, row: dict) -> list[Problem]:
    """a safety or legal message's case, for the chat's state; what an unread message is about is not known."""
    if scope not in ("safety", "legal"):
        return []
    return [Problem(case_type=scope, case_id=row["case_id"], ticket_id=row.get("ticket_id"), stands="with_a_person")]


def unread_node(state: RunState, runtime: Run) -> dict:
    """every model intake may ask has said its daily quota is used up: a person reads the message instead of a
    guess from rules."""
    return to_a_person_at_once(state, runtime, "unread")
