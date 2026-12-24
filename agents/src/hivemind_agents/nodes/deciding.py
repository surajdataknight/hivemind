"""deciding and acting: the business's rules, who may act (support alone, the reviewer first, a person), the action
itself and what the customer is told of it."""

from hivemind_agents import replies
from hivemind_agents.backend_client import ActionRefused
from hivemind_agents.capabilities import (action_gateway, approval_router, case_manager, communicator, eligibility,
                                          policy_provider, progress_reporter, resolver, reviewer)
from hivemind_agents.contracts import Decision, Reply, RunState
from hivemind_agents.nodes.run import case_of, decision_meta, decision_of, issue_of, Run
from hivemind_agents.tracing import set_output


def decide_node(state: RunState, runtime: Run) -> dict:
    """what the business's rules allow on the case, from the fact sheet (none for a cancellation), and how the case
    goes. the resolution planner proposes the way to pay only when support may act alone."""
    ctx, case, issue = runtime.context, case_of(state), issue_of(state)
    sheet = state.get("fact_sheet")
    board_now = list(state.get("boards", {}).get(case.case_id, []))
    several = len(state["intake"].issues) > 1
    runtime.stream_writer(progress_reporter.event("decision", "started"))
    with ctx.tracer.capability("policy_eligibility_engine") as span:
        if case.state != "DECIDING":
            case = case_manager.move(case, "DECIDING", ctx.backend, "checks_done" if sheet else "short_path")
        inputs = eligibility.inputs_for(issue, sheet, board_now)
        answer = eligibility.evaluate(case.case_id, inputs, ctx.backend)
        span.set_attribute("hivemind.rules_version", answer["rules_version"])
        set_output(span, answer)
    with ctx.tracer.capability("approval_router") as span:
        route, why = approval_router.route(answer, sheet, several, issue.money_to, board_now,
                                           disputed=case.disputes > 0, injection=issue.injection_suspect)
        if route == "review" and not ctx.reviewer:  # the reviewer switched off: what it would have looked at goes
            route, why = "auto", why + ["review: switched off (an evaluation run)"]  # ahead as the rules allow
        span.set_attribute("hivemind.route", route)
        set_output(span, why)
    proposal = None
    if route in ("auto", "review"):
        with ctx.tracer.capability("resolution_planner") as span:
            proposal = resolver.propose(answer, issue.money_to)
            span.set_attribute("hivemind.proposal.source", proposal.source)
            set_output(span, proposal.model_dump(mode="json"))
    runtime.stream_writer(progress_reporter.event("decision", "finished"))
    decision = Decision(route=route, why=why, inputs=inputs, eligibility=answer, proposal=proposal)
    return {"case": case, "decision": decision}


def after_decide(state: RunState) -> str:
    route = decision_of(state).route
    return {"auto": "act", "review": "review", "person": "to_person"}.get(route, "explain")


def review_node(state: RunState, runtime: Run) -> dict:
    """the reviewer looks at the proposal with a fresh context; its answer, fenced by code, decides between
    acting alone and a person."""
    ctx, case, decision = runtime.context, case_of(state), decision_of(state)
    board_now = list(state.get("boards", {}).get(case.case_id, []))
    runtime.stream_writer(progress_reporter.event("review", "started"))
    with ctx.tracer.capability("independent_reviewer", uses_llm=True) as span:
        policy = policy_provider.sections_for(case.case_type, ctx.backend)
        result, proposal = reviewer.review(case.case_type, state.get("fact_sheet"), board_now, decision, policy,
                                           ctx.llm, decision.why, now=case.at)
        span.set_attribute("hivemind.review.outcome", result.outcome)
        span.set_attribute("hivemind.review.rounds", len(result.rounds))
        set_output(span, result.model_dump(mode="json"))
    runtime.stream_writer(progress_reporter.event("review", "finished"))
    if result.outcome == "to_a_person":
        decided = decision.model_copy(update={"route": "person", "why": decision.why + [result.why],
                                              "review": result})
    else:
        decided = decision.model_copy(update={"route": "auto", "why": decision.why + [result.why],
                                              "review": result, "proposal": proposal})
    return {"decision": decided}


def after_review(state: RunState) -> str:
    return "act" if decision_of(state).route == "auto" else "to_person"


def _record(state: RunState) -> dict:
    return action_gateway.record(case_of(state), issue_of(state), state.get("fact_sheet"), decision_of(state))


def _keep_outcome(state: RunState, runtime: Run, outcome: str, body: dict) -> dict:
    """the decision record of a case decided without moving money. when the business refuses it or does not answer,
    the reply still goes out and the decision stays with it in the chat's own record (what to add to its meta)."""
    ctx, case = runtime.context, case_of(state)
    try:
        kept = action_gateway.keep_outcome(case.case_id, outcome, body, ctx.backend, ctx.rng, ctx.retry_sleep)
        return {"decision_record_id": kept["decision_record_id"]}
    except ActionRefused as exc:
        return {"record_refused": exc.detail}
    except action_gateway.StillPending as exc:
        return {"record_pending": str(exc)[:200]}


def _with_a_person(state: RunState, runtime: Run, extra: dict | None = None) -> dict:
    """the decision is kept, and the case waits for a person: neutral words, never why."""
    case = case_of(state)
    kept = _keep_outcome(state, runtime, "to_a_person", {**_record(state), **(extra or {})})
    meta = {**decision_meta(state), **kept}
    if extra:
        meta.update(extra)
    parts = decision_of(state).eligibility.get("parts", [])
    if case.case_type == "cancellation" and any(p["rule"] == "cancel.packing_started" for p in parts):
        text = replies.cannot_cancel(case.order)
    else:
        text = replies.with_a_person(case.case_type)
    return {"piece": Reply(kind="waiting_for_person", text=text, case_state="AWAITING_HUMAN", meta=meta)}


def to_person_node(state: RunState, runtime: Run) -> dict:
    with runtime.context.tracer.capability("approval_router") as span:
        span.set_attribute("hivemind.reply.kind", "waiting_for_person")
        return _with_a_person(state, runtime)


def explain_node(state: RunState, runtime: Run) -> dict:
    """nothing is owed, or it was already refunded: the decision is kept and the reply says so, from a template. a
    cancellation an earlier run was making finds its order cancelled: if that run cancelled it, the reply says what
    was done (the business hands back its first answer under the case's key)."""
    ctx, case, decision = runtime.context, case_of(state), decision_of(state)
    parts = decision.eligibility.get("parts", [])
    outcome = "already_refunded" if decision.route == "already_refunded" else "nothing_owed"
    if case.case_type == "cancellation" and case.was_acting and parts and parts[0]["why"] == "order_cancelled":
        with ctx.tracer.capability("action_gateway") as span:
            case = case_manager.move(case, "ACTIONING", ctx.backend, "acting")
            state = {**state, "case": case}
            request = action_gateway.cancel_request(case.case_id, decision.inputs, _record(state))
            try:
                made = action_gateway.cancelled_before(request, ctx.backend, ctx.retry_sleep)
            except action_gateway.StillPending as exc:
                span.set_attribute("hivemind.action.pending", str(exc)[:200])
                return {"case": case, "unconfirmed": exc.request,
                        "piece": Reply(kind="pending_system", text=replies.PENDING_SYSTEM,
                                       case_state="PENDING_SYSTEM", meta=decision_meta(state))}
            span.set_attribute("hivemind.action.replayed", made is not None)
        if made is not None:
            meta = {**decision_meta(state), "action": made, "decision_record_id": made["decision_record_id"]}
            text = replies.cancelled(case.order, made["refund"])
            return {"case": case, "acted": {**request, "made": made},
                    "piece": Reply(kind="cancelled", text=text, case_state="RESOLVED", meta=meta)}
    with ctx.tracer.capability("customer_communicator") as span:
        kept = _keep_outcome(state, runtime, outcome, _record(state))
        if outcome == "already_refunded":
            text = replies.already_refunded(case.order, sum(p["max_amount_paise"] for p in parts))
        elif case.case_type == "cancellation":
            text = replies.nothing_to_cancel(case.order, parts[0]["why"] if parts else "")
        else:
            text = replies.nothing_owed_payment(case.order)
        span.set_attribute("hivemind.reply.kind", outcome)
        return {"case": case, "piece": Reply(kind=outcome, text=text, case_state="RESOLVED",
                                             meta={**decision_meta(state), **kept})}


def act_node(state: RunState, runtime: Run) -> dict:
    """the action, under its key; then the reply says what was done. the business's own re-check can refuse it (a
    person decides), and a business that does not answer leaves the case waiting on the system."""
    ctx, case, decision = runtime.context, case_of(state), decision_of(state)
    proposal = decision.proposal
    assert proposal is not None  # only a proposal is acted on
    runtime.stream_writer(progress_reporter.event("action", "started"))
    with ctx.tracer.capability("action_gateway") as span:
        case = case_manager.move(case, "ACTIONING", ctx.backend, "acting")
        state = {**state, "case": case}
        request = action_gateway.request_for(case.case_id, decision, _record(state), case.disputes)
        parts = [p.model_dump() for p in proposal.parts]
        try:
            made = action_gateway.act(request, ctx.backend, ctx.retry_sleep)
        except ActionRefused as exc:
            span.set_attribute("hivemind.action.refused", exc.detail[:200])
            return {"case": case, **_with_a_person(state, runtime, {"refused": exc.detail})}
        except action_gateway.StillPending as exc:
            span.set_attribute("hivemind.action.pending", str(exc)[:200])
            return {"case": case, "unconfirmed": {**request, "parts": parts},
                    "piece": Reply(kind="pending_system", text=replies.PENDING_SYSTEM,
                                   case_state="PENDING_SYSTEM", meta=decision_meta(state))}
        span.set_attribute("hivemind.action.replayed", made["replayed"])
        set_output(span, made)
    runtime.stream_writer(progress_reporter.event("action", "finished"))
    meta = {**decision_meta(state), "action": made, "decision_record_id": made["decision_record_id"]}
    acted = {**request, "parts": parts, "made": made}
    if proposal.kind == "cancel":
        return {"case": case, "acted": acted,
                "piece": Reply(kind="cancelled", text=replies.cancelled(case.order, made["refund"]),
                               case_state="RESOLVED", meta=meta)}
    with ctx.tracer.capability("customer_communicator", uses_llm=True) as span:
        text, how = communicator.compose_refund(state["guard"].sanitised_text, made, parts,
                                                proposal.explanation_points, ctx.llm,
                                                ctx.out.writer(runtime.stream_writer),
                                                issue_of(state).injection_suspect)
        span.set_attribute("hivemind.reply.source", how["source"])
        set_output(span, text)
    kind = "wallet_credited" if made["destination"] == "wallet" else "refunded"
    return {"case": case, "acted": acted, "piece": Reply(kind=kind, text=text, case_state="RESOLVED",
                                                         meta={**meta, "communicator": how})}
