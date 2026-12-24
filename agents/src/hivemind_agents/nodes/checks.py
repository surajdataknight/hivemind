"""a claim's checks: the plan, the waves of checks, and the fact sheet they add up to."""

import time

from langgraph.types import Send

from hivemind_agents import board, scheduler
from hivemind_agents.capabilities import planner, progress_reporter, reconciler
from hivemind_agents.capabilities.registry import CheckInput
from hivemind_agents.contracts import Plan, RunState, TaskOutcome
from hivemind_agents.nodes.run import case_of, issue_of, lease_of, plan_of, Run, RunContext
from hivemind_agents.tracing import set_output


def plan_node(state: RunState, runtime: Run) -> dict:
    ctx, case = runtime.context, case_of(state)
    usage = (ctx.llm.calls, ctx.llm.tokens)  # the case's model budget counts from here
    started = time.monotonic()
    with ctx.tracer.capability("check_planner") as span:
        plan = planner.plan_for(case.case_type, issue_of(state), ctx.checks, set(state["identity"].scopes))
        span.set_attribute("hivemind.plan.runnable", plan.runnable)
        span.set_attribute("hivemind.plan.checks", len(plan.tasks))
        set_output(span, plan.model_dump(mode="json"))
    _keep_plan(state, ctx, plan, {})
    if plan.runnable:
        runtime.stream_writer(progress_reporter.event(None, "started"))
    return {"plan": plan, "plan_started": started, "plan_usage": usage, "fact_sheet": None}


def after_plan(state: RunState) -> str:
    return "schedule" if plan_of(state).runnable else "waiting_for_person"


def _keep_plan(state: RunState, ctx: RunContext, plan: Plan, outcomes: dict[str, TaskOutcome]) -> None:
    """the plan and what became of each check so far, for anyone watching the case (the scenario panel)."""
    case = case_of(state)
    about = {"case_type": case.case_type, "order_id": case.order_id, "customer_id": state["identity"].customer_id,
             "conversation_id": state["conversation_id"]}
    ctx.cases.save_plan(lease_of(ctx, case.case_id), about, plan.model_dump(mode="json"),
                        {tid: o.model_dump(mode="json", exclude={"findings"}) for tid, o in outcomes.items()})


def _outcomes_of(state: RunState, case_id: str) -> dict[str, TaskOutcome]:
    prefix = f"{case_id}/"
    return {key[len(prefix):]: outcome for key, outcome in state.get("outcomes", {}).items() if key.startswith(prefix)}


def _budget_stop(state: RunState, ctx: RunContext) -> str | None:
    calls_at, tokens_at = state.get("plan_usage") or (ctx.llm.calls, ctx.llm.tokens)
    return scheduler.over_budget(state.get("plan_started"), time.monotonic(), ctx.llm.calls - calls_at,
                                 ctx.llm.tokens - tokens_at)


def schedule_node(state: RunState, runtime: Run) -> dict:
    """after each wave: the findings of the checks that just finished go on the board (one writer, under the case's
    lease). checks that cannot run any more are recorded as blocked, or as not run when the case is over a budget."""
    ctx, plan, case = runtime.context, plan_of(state), case_of(state)
    with ctx.tracer.capability("scheduler") as span:
        decided = _outcomes_of(state, case.case_id)
        update: dict = {}

        def record(outcomes: dict[str, TaskOutcome]) -> None:
            decided.update(outcomes)
            update.setdefault("outcomes", {}).update(
                {scheduler.key(case.case_id, task_id): o for task_id, o in outcomes.items()})

        fresh = {task_id: o for task_id, o in decided.items() if o.status == "done" and not o.posted}
        if fresh:
            posted = board.post(case.case_id, [f for o in fresh.values() for f in o.findings], ctx.cases)
            span.set_attribute("hivemind.findings.dropped", len(posted.dropped))
            update["boards"] = posted.update()["boards"]
            record({task_id: o.model_copy(update={"posted": True}) for task_id, o in fresh.items()})
        stop = _budget_stop(state, ctx)
        if stop:
            span.set_attribute("hivemind.plan.stopped", stop)
            record({t.task_id: TaskOutcome(task_id=t.task_id, status="not_run", error=stop)
                    for t in plan.tasks if t.task_id not in decided})
        while stuck := scheduler.blocked(plan.tasks, decided):
            record({t.task_id: TaskOutcome(task_id=t.task_id, status="blocked", error="a check it needs did not finish")
                    for t in stuck})
        span.set_attribute("hivemind.checks.decided", len(decided))
        span.set_attribute("hivemind.checks.done", sum(1 for o in decided.values() if o.status == "done"))
    if update:
        _keep_plan(state, ctx, plan, decided)
    return update


def fan_out(state: RunState):
    """the wave: every check whose checks are done, at most MAX_PARALLEL, side by side (LangGraph Send)."""
    case = case_of(state)
    ready_now = scheduler.ready(plan_of(state).tasks, _outcomes_of(state, case.case_id))[:scheduler.MAX_PARALLEL]
    if not ready_now:
        return "reconcile"
    on_board = list(state.get("boards", {}).get(case.case_id, []))
    return [Send("investigate", {"task": task, "case": case, "board": on_board,
                                 "started": state.get("plan_started"), "issue": state.get("issue")})
            for task in ready_now]


def investigate_node(payload: dict, runtime: Run) -> dict:
    """one check, within its own time limit and the case's clock."""
    ctx, task, case = runtime.context, payload["task"], payload["case"]
    started = payload.get("started")
    runtime.stream_writer(progress_reporter.event(task.capability, "started"))
    with ctx.tracer.capability(f"check {task.capability}") as span:
        check = CheckInput(case, ctx.backend, issue=payload.get("issue"), board=tuple(payload["board"]), llm=ctx.llm)
        outcome = scheduler.run_task(task, ctx.checks[task.capability], check, ctx.retry_sleep, ctx.rng,
                                     deadline=lambda: scheduler.seconds_left(started, time.monotonic()))
        span.set_attribute("hivemind.check.status", outcome.status)
        span.set_attribute("hivemind.check.attempts", outcome.attempts)
        set_output(span, outcome.model_dump(mode="json"))
    runtime.stream_writer(progress_reporter.event(task.capability, "finished"))
    return {"outcomes": {scheduler.key(case.case_id, task.task_id): outcome}}


def reconcile_node(state: RunState, runtime: Run) -> dict:
    """the fact sheet of the board, kept with the plan and what became of each check."""
    ctx, case, plan = runtime.context, case_of(state), plan_of(state)
    decided = _outcomes_of(state, case.case_id)
    found = list(state.get("boards", {}).get(case.case_id, []))
    with ctx.tracer.capability("evidence_reconciler") as span:
        sheet = reconciler.reconcile(case.case_id, issue_of(state), found, plan, decided)
        span.set_attribute("hivemind.fact_sheet.verdict", sheet.verdict)
        set_output(span, sheet.model_dump(mode="json"))
    ctx.cases.save_fact_sheet(lease_of(ctx, case.case_id), sheet)
    return {"fact_sheet": sheet}
