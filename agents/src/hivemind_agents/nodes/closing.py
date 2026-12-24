"""closing: each case moved to where its part of the reply left it, a person's cases handed over, and one reply made
of the parts."""

from hivemind_agents import conversation, replies
from hivemind_agents.backend_client import BackendError
from hivemind_agents.capabilities import case_manager, escalation
from hivemind_agents.contracts import CaseRef, Reply, RunState
from hivemind_agents.nodes.reading import ALSO
from hivemind_agents.nodes.run import (case_of, chat_of, decision_meta, issue_of, piece_of, Run, RunContext,
                                       words_for_ticket)


def _reason(piece: Reply) -> str:
    if piece.kind == "waiting_for_person":
        if "reason" in piece.meta:
            return piece.meta["reason"]
        if "disputes" in piece.meta:
            return "second_dispute"
        if "decision" in piece.meta:  # the rules or the router sent it to a person
            return "refused_at_action" if "refused" in piece.meta else "decided_a_person"
        return "fact_sheet_" + piece.meta["fact_sheet"]["verdict"] if "fact_sheet" in piece.meta else "no_path_yet"
    if piece.kind in ("refunded", "wallet_credited", "cancelled"):
        return piece.kind
    if piece.kind in ("nothing_owed", "already_refunded", "pending_system"):
        return piece.kind
    return "money_owed" if piece.case_state == "AWAITING_HUMAN" else "answered"


def _handover(state: RunState, ctx: RunContext, case: CaseRef, piece: Reply) -> dict:
    """what the ticket of a case handed to a person carries: the case file, all from code."""
    reason = _reason(piece)
    found = list(state.get("boards", {}).get(case.case_id, []))
    sheet = state.get("fact_sheet")
    if not found:  # handed over before this message's checks ran (a second dispute): what the case found before
        found = ctx.cases.findings(case.case_id)
        if sheet is None:
            sheet = next(reversed(ctx.cases.fact_sheets(case.case_id)), None)
    finding = state.get("finding")
    coupon = None
    if finding is not None and finding.owed:
        coupon = {"code": finding.code, "outcome": finding.outcome, "due_discount_paise": finding.due_discount_paise,
                  "applied_discount_paise": finding.applied_discount_paise,
                  "difference_paise": finding.difference_paise, "evidence": finding.evidence_refs[:3]}
    trip = (escalation.trip_records(case.order_id, ctx.backend) if case.case_type == "delivery_partner_behaviour"
            else None)
    case_file = escalation.handoff(case, issue_of(state), reason, sheet=sheet,
                                   decision=state.get("decision"), board=found, refused=piece.meta.get("refused"),
                                   coupon=coupon, trip=trip,
                                   customer_words=words_for_ticket(state, ctx, case.case_id, "kept"))
    identity = state["identity"]
    return {"case_id": case.case_id, "case_type": case.case_type, "order_id": case.order_id,
            "conversation_id": state["conversation_id"], "customer_id": identity.customer_id,
            "session_id": identity.session_id, "person_state": case.state, "reason": reason, "case_file": case_file,
            "risk": escalation.risk_of(found)}


def close_case_node(state: RunState, runtime: Run) -> dict:
    """the case manager moves the case to where its part of the reply left it and lets go of it; the part carries
    the case with it. a case it hands to a person goes on the hand-over list with its case file. an action the
    business did not confirm is kept for the sweep; so is one it answered when the case cannot be moved after it
    (the business went down): the case stays acting and the customer hears it is not confirmed yet."""
    ctx, case, piece = runtime.context, case_of(state), piece_of(state)
    update: dict = {}
    keep = None  # the action kept for the sweep (sweep.py)
    with ctx.tracer.capability("case_manager") as span:
        if piece.case_state and piece.case_state != case.state:
            if piece.case_state in case_manager.WITH_A_PERSON and ctx.hand_over is not None:
                handover = _handover(state, ctx, case.model_copy(update={"state": piece.case_state}), piece)
                ctx.hand_over(handover)  # saved first: a process that dies after the move still gets the ticket
                case = case_manager.move(case, piece.case_state, ctx.backend, _reason(piece))
                update["handovers"] = [handover]
            else:
                try:
                    case = case_manager.move(case, piece.case_state, ctx.backend, _reason(piece))
                except BackendError as exc:
                    keep = state.get("unconfirmed") or state.get("acted")
                    if case.state != "ACTIONING" or keep is None or case.case_id not in ctx.cases.leases:
                        raise
                    span.set_attribute("hivemind.case.not_moved", str(exc)[:200])
                    piece = Reply(kind="pending_system", text=replies.PENDING_SYSTEM, case_state=case.state,
                                  meta=decision_meta(state))
                    ctx.out.part_replaced(runtime.stream_writer, piece.text)
                if case.state in case_manager.WITH_A_PERSON:
                    update["handovers"] = [_handover(state, ctx, case, piece)]
        if keep is None and case.state == "PENDING_SYSTEM":
            keep = state.get("unconfirmed")
        if keep and case.case_id in ctx.cases.leases:
            # kept under this run's lease: a later run of the case takes it over
            ctx.cases.keep_unconfirmed(ctx.cases.leases[case.case_id], state["conversation_id"], ctx.message_seq,
                                       keep)
            update["unconfirmed"] = update["acted"] = None
        case_manager.finish(case, ctx.backend)
        ctx.cases.release(case.case_id)
        span.set_attribute("hivemind.case_id", case.case_id)
        span.set_attribute("hivemind.case.state", case.state)
        if piece.kind != "person_asks":  # a question is shown last (reply_node)
            ctx.out.part_done(piece.text)
        claimed = state.get("claimed") or []
        return {**update, "case": case,
                "worked": [conversation.worked(chat_of(state), issue_of(state), claimed, case, piece)],
                "pieces": [piece.model_copy(update={"case_id": case.case_id, "case_state": case.state})]}


def after_close_case(state: RunState) -> str:
    return "triage" if state.get("todo") else "reply"


def _photo_note(state: RunState, ctx: RunContext) -> list[str]:
    """what the customer is told of a photo no check looked at: it is on the case a person gets, or was not used."""
    kept = list(ctx.photos.values()).count("kept")
    if kept:
        return [replies.photo_on_case(kept)]
    unused = state.get("photos") and not ctx.photos and (state.get("seen") or state.get("ask"))
    return [replies.PHOTO_NOT_USED] if unused else []


def reply_node(state: RunState, runtime: Run) -> dict:
    """one reply: the parts in the order of the issues, a word on items named that are not on their order, on a photo
    no check looked at and on words beside an answer that no problem was read from, then one question, if any: a
    person's before ours, each other question waiting in the one before it."""
    ctx = runtime.context
    pieces, ask = list(state.get("pieces", [])), state.get("ask")
    parts = [p for p in pieces if p.kind != "person_asks"]
    asks = [p for p in pieces if p.kind == "person_asks"] + ([ask] if ask is not None else [])
    if not pieces and ask is None:  # cannot happen: every issue adds a part or a question; kept as a guard
        return {"reply": Reply(kind="clarify", text=replies.CLARIFY)}
    also = state["intake"].also
    note = ([replies.not_on_order(x["order_id"], x["items"]) for x in state.get("not_on_order", [])]
            + _photo_note(state, ctx) + ([ALSO[also]] if also else []))
    if len(parts) + len(asks) == 1:
        only = (parts + asks)[0]
        if note:
            ctx.out.finish(runtime.stream_writer, note + [q.text for q in asks])
            only = only.model_copy(update={"text": replies.PART_BREAK.join(
                [p.text for p in parts] + note + [q.text for q in asks])})
        return {"reply": only}
    with ctx.tracer.capability("reply") as span:
        cases = [p for p in pieces if p.case_id]
        meta: dict = {"parts": [{"kind": p.kind, "case_id": p.case_id, "case_state": p.case_state, "meta": p.meta}
                                for p in pieces]}
        if ask is not None:
            if ask.text == replies.which_order():  # after other parts, say which problem the question is about
                ask = ask.model_copy(update={"text": replies.which_order(ask.meta["pending"]["case_type"])},
                                     deep=True)
                ask.meta["pending"]["question"] = ask.text
                asks[-1] = ask
            meta["parts"].append({"kind": ask.kind, "case_id": None, "case_state": None, "meta": {}})
        first = asks[0] if asks else None
        if first is not None:
            held = conversation.in_turn([{"pending": q.meta["pending"], "chips": [c.model_dump() for c in q.chips]}
                                         for q in asks])
            assert held is not None  # there is a first one
            meta["pending"] = held["pending"]
        last = note + ([first.text] if first else [])
        text = replies.PART_BREAK.join([p.text for p in parts] + last)
        ctx.out.finish(runtime.stream_writer, last)
        span.set_attribute("hivemind.reply.parts", len(meta["parts"]))
        return {"reply": Reply(kind="several", text=text, chips=first.chips if first else [],
                               case_id=cases[0].case_id if cases else None,
                               case_state=cases[0].case_state if cases else None, meta=meta)}
