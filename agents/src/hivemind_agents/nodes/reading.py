"""reading the message: the input guard, the answer to an executive's question, intake beside the injection check, and
the replies that need no case."""

import contextvars
from concurrent.futures import ThreadPoolExecutor

from langgraph.graph import END

from hivemind_agents import conversation, replies
from hivemind_agents.backend_client import ActionRefused
from hivemind_agents.capabilities import injection_check, input_guard, intake, progress_reporter, triage
from hivemind_agents.contracts import Chip, Reply, RunState
from hivemind_agents.llm import AllUsedUp
from hivemind_agents.nodes.run import answer_the_person, chat_of, pending_of, question_of, Run, RunContext, then_ask
from hivemind_agents.nodes.special_cases import to_a_person_at_once
from hivemind_agents.tracing import set_output


def guard_node(state: RunState, runtime: Run) -> dict:
    if state.get("hint") is None:  # a button press carries no words to read
        runtime.stream_writer(progress_reporter.reading())
    with runtime.context.tracer.capability("input_guard") as span:
        ctx = runtime.context
        result = input_guard.guard(state["raw_text"], ctx.vault, ctx.known, ctx.finder,
                                   keep=lambda: input_guard.order_words(ctx.backend))
        set_output(span, result.model_dump())
        return {"guard": result}


def after_guard(state: RunState) -> str:
    pending = state.get("pending") or {}
    return "pass_answer" if pending.get("asks") == "info_for_person" else "intake"


def pass_answer_node(state: RunState, runtime: Run) -> dict:
    """the customer's answer to the executive's question goes to the ticket as they wrote it (tokens for personal
    data), and the case goes back to the person; no model reads it. a question it was asked before comes again. a
    case settled since, after the customer wrote about it in another chat, wants no answer: the message is read as
    any other."""
    ctx, pending = runtime.context, pending_of(state)
    older = pending.get("before") or {}
    with ctx.tracer.capability("escalation_ticketing") as span:
        span.set_attribute("hivemind.case_id", pending["case_id"])
        try:
            answer_the_person(state, ctx, span, pending["case_id"], pending["ticket_id"], pending["back_to"])
        except ActionRefused as exc:
            span.set_attribute("hivemind.case.not_waiting", exc.detail[:200])
            return {"pending": intake.photo_sent(older.get("pending"), state.get("photos")),
                    "pending_chips": older.get("chips") or []}
        about = conversation.by_case(chat_of(state), pending["case_id"])
        reply = Reply(kind="answer_passed_on", text=replies.ANSWER_PASSED_ON, case_id=pending["case_id"],
                      case_state=pending["back_to"])
        return {"reply": then_ask(reply, older) if older else reply, "worked": [about] if about else []}


def after_pass_answer(state: RunState) -> str:
    return END if state.get("reply") is not None else "intake"


def _injection_check(ctx: RunContext, cleaned: str, written: str) -> tuple[str, str]:
    with ctx.tracer.capability("input_guard", uses_llm=True) as span:
        label, source = injection_check.check(cleaned, written, ctx.llm)
        span.set_attribute("hivemind.injection.label", label)
        span.set_attribute("hivemind.injection.source", source)
        return label, source


def intake_node(state: RunState, runtime: Run) -> dict:
    """a message intake's model reads gets the injection check side by side, so neither waits on the other; one
    the rules read at once (a greeting, where is my order, a clean answer to our question) gets the patterns, and a
    button press, which carries no words the customer typed, nothing. a message that tries to give the system orders
    marks its issues, and the approval router sends their cases to a person."""
    ctx, hint, pending = runtime.context, state.get("hint"), state.get("pending")
    cleaned, written = state["guard"].sanitised_text, state["raw_text"]
    pool = asked = None
    label = "none"
    if intake.reads_by_rules(cleaned, hint, pending, state.get("photos")):
        label = "none" if hint is not None else injection_check.by_patterns(written)
    else:
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="injection")
        asked = pool.submit(contextvars.copy_context().run, _injection_check, ctx, cleaned, written)
    try:
        with ctx.tracer.capability("intake_triage", uses_llm=True) as span:
            recent = triage.recent_orders(ctx.backend)
            try:
                result = intake.intake(cleaned, hint, pending, state.get("history", []), recent, ctx.llm,
                                       state.get("photos"), chat_of(state))
            except AllUsedUp as exc:  # no model can read it today: a person reads it (a short busy spell still fails)
                span.set_attribute("hivemind.intake.unread", str(exc)[:300])
                if asked is not None:
                    label, _ = asked.result()  # its own models are used up too: it ends at once, with the patterns
                return {"recent_orders": recent, "unread": True, "todo": [], **_flagged(pending, label)}
            span.set_attribute("hivemind.intake.source", result.source)
            set_output(span, result.model_dump())
            if asked is not None:
                label, _ = asked.result()
            span.set_attribute("hivemind.injection.label", label)
    finally:
        if pool is not None:
            pool.shutdown(wait=False)  # a read that failed does not wait for it
    if label != "none":
        result = result.model_copy(update={"issues": [
            i if i.injection_suspect else i.model_copy(update={"injection_suspect": label}) for i in result.issues]})
    update = {"recent_orders": recent, "intake": result, "todo": list(result.issues),
              "worked": [conversation.left(i) for i in result.dropped], **_flagged(pending, label)}
    if result.stopped and after_intake({"intake": result}) == "triage":  # something else is answered after it
        update["pieces"] = [Reply(kind="dropped", text=replies.DROPPED_FIRST)]
        ctx.out.part_done(replies.DROPPED_FIRST)
    return update


def _flagged(pending: dict | None, label: str) -> dict:
    """our open question, marked when the message that leaves it open, or only answers it for later, tries to give the
    system orders."""
    if label == "none" or not pending or pending.get("injection_suspect"):
        return {}
    return {"pending": {**pending, "injection_suspect": label}}


def after_intake(state: RunState) -> str:
    if state.get("unread"):
        return "unread"
    result = state["intake"]
    if result.ask_again:
        return "ask_again"
    if result.language != "en" or result.scope != "in_scope" or result.needs_clarification or not result.issues:
        return "fixed_reply"
    return "triage"


def ask_again_node(state: RunState, runtime: Run) -> dict:
    """the message is about our question and does not answer it: the same question again, with its buttons."""
    with runtime.context.tracer.capability("fixed_reply") as span:
        span.set_attribute("hivemind.reply.kind", "ask_again")
        pending = pending_of(state)
        text = replies.ask_again(question_of(pending))
        if state.get("photos") and pending.get("case_type") in intake.PHOTO_TYPES:
            text = f"{replies.photo_waits(len(state['photos']))} {text}"
        return {"reply": Reply(kind="ask_again", text=text,
                               chips=[Chip(**chip) for chip in state.get("pending_chips") or []],
                               meta={"pending": pending})}


ALSO = {"out_of_scope": replies.OUT_OF_SCOPE, "clarify": replies.CLARIFY, "english_only": replies.ENGLISH_ONLY}


def _fixed_reply(state: RunState) -> Reply:
    result = state["intake"]
    if result.language != "en":
        kind, text = "english_only", replies.ENGLISH_ONLY
    elif result.scope == "out_of_scope":
        kind, text = "out_of_scope", replies.OUT_OF_SCOPE
    elif result.scope == "safety":
        kind, text = "safety", replies.SAFETY
    elif result.scope == "legal":
        kind, text = "legal", replies.LEGAL
    elif result.stopped:
        kind, text = "dropped", replies.DROPPED
        if result.also:
            text = replies.DROPPED_FIRST + replies.PART_BREAK + ALSO[result.also]
    elif result.scope == "small_talk":
        thanks = intake.THANKS.match(state["guard"].sanitised_text)
        kind, text = ("thanks", replies.THANKS) if thanks else ("greeting", replies.GREETING)
    else:
        kind, text = "clarify", replies.CLARIFY
    return Reply(kind=kind, text=text)


def fixed_reply_node(state: RunState, runtime: Run) -> dict:
    result = state["intake"]
    if result.language == "en" and result.scope in ("safety", "legal"):
        return to_a_person_at_once(state, runtime, result.scope)
    with runtime.context.tracer.capability("fixed_reply") as span:
        reply = _fixed_reply(state)
        if state.get("photos") and reply.kind in ("clarify", "greeting"):
            reply.text += f" {replies.photo_waits(len(state['photos']))}"
        if result.still_waiting and state.get("pending"):  # our question went unanswered: it follows the reply
            reply = then_ask(reply, {"pending": state["pending"], "chips": state.get("pending_chips")})
            span.set_attribute("hivemind.reply.question_follows", True)
        span.set_attribute("hivemind.reply.kind", reply.kind)
        return {"reply": reply}
