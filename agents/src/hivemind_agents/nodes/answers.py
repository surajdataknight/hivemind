"""issues answered with no claim to check: where is my order, a coupon, and a case type a person takes."""

from hivemind_agents import conversation, replies
from hivemind_agents.capabilities import communicator, order_status, policy_provider, promotions_investigator
from hivemind_agents.contracts import Reply, RunState
from hivemind_agents.nodes.run import case_of, chat_of, issue_of, Run
from hivemind_agents.tracing import set_output


def order_status_node(state: RunState, runtime: Run) -> dict:
    ctx, issue = runtime.context, issue_of(state)
    before = conversation.by_case(chat_of(state), case_of(state).case_id)
    with ctx.tracer.capability("order_status") as span:
        text, facts = order_status.order_status(issue.order, ctx.backend, why=issue.wants == "why",
                                                told=before is not None and before.late_min is not None)
        set_output(span, facts)
        return {"piece": Reply(kind="order_status", text=text, case_state="RESOLVED", meta={"facts": facts})}


def promotions_node(state: RunState, runtime: Run) -> dict:
    ctx, issue = runtime.context, issue_of(state)
    with ctx.tracer.capability("promotions_investigator") as span:
        assert issue.coupon_code is not None  # triage asks for it first
        finding = promotions_investigator.investigate(issue.order, issue.coupon_code, ctx.backend)
        set_output(span, finding.model_dump())
        return {"finding": finding}


def policy_node(state: RunState, runtime: Run) -> dict:
    ctx, issue = runtime.context, issue_of(state)
    with ctx.tracer.capability("policy_knowledge_provider") as span:
        sections = policy_provider.sections_for(issue.case_type, ctx.backend, coupon_code=issue.coupon_code)
        set_output(span, [s.ref for s in sections])
        return {"policy": sections}


def communicator_node(state: RunState, runtime: Run) -> dict:
    ctx, finding, policy = runtime.context, state["finding"], state["policy"] or []
    assert finding is not None  # the step before this one
    with ctx.tracer.capability("customer_communicator", uses_llm=True) as span:
        text, record = communicator.compose(state["guard"].sanitised_text, finding, policy, ctx.llm,
                                            ctx.out.writer(runtime.stream_writer), issue_of(state).injection_suspect)
        span.set_attribute("hivemind.reply.source", record["source"])
        set_output(span, text)
        meta = {"finding": finding.model_dump(mode="json"), "policy_refs": [s.ref for s in policy],
                "evidence_refs": finding.evidence_refs + [s.evidence_ref for s in policy], "communicator": record}
        return {"piece": Reply(kind=f"coupon_{finding.outcome}", text=text,
                               case_state="AWAITING_HUMAN" if finding.owed else "RESOLVED", meta=meta)}


def waiting_node(state: RunState, runtime: Run) -> dict:
    with runtime.context.tracer.capability("fixed_reply") as span:
        span.set_attribute("hivemind.reply.kind", "waiting_for_person")
        if case_of(state).case_type == "delivery_partner_behaviour":  # a report a person reads
            return {"piece": Reply(kind="waiting_for_person", text=replies.partner_report(),
                                   case_state="AWAITING_HUMAN", meta={"reason": "partner_report"})}
        text = replies.waiting_for_person(case_of(state).case_type)
        sheet = state.get("fact_sheet")
        meta = {"fact_sheet": {"verdict": sheet.verdict}} if sheet else {}
        return {"piece": Reply(kind="waiting_for_person", text=text, case_state="AWAITING_HUMAN", meta=meta)}
