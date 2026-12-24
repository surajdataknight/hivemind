"""reading the message: the input guard, intake beside the injection check, what a person who asked the customer gets of
it, and the replies that need no case."""

import contextvars
from concurrent.futures import ThreadPoolExecutor

from langgraph.graph import END

from hivemind_agents import conversation, replies
from hivemind_agents.backend_client import ActionRefused, BackendError
from hivemind_agents.capabilities import injection_check, input_guard, intake, progress_reporter, triage
from hivemind_agents.contracts import Chip, Reply, RunState
from hivemind_agents.llm import AllUsedUp
from hivemind_agents.nodes.run import (answer_the_person, chat_of, pending_of, question_of, Run, RunContext, then_ask,
                                       words_for_ticket)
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
    system orders. a person's question before it is not: they read the message themselves."""
    if label == "none" or not pending or pending.get("injection_suspect"):
        return {}
    if conversation.by_a_person(pending):
        before = pending.get("before") or {}
        flagged = _flagged(before.get("pending"), label)
        return {"pending": {**pending, "before": {**before, **flagged}}} if flagged else {}
    return {"pending": {**pending, "injection_suspect": label}}


def after_intake(state: RunState) -> str:
    if state.get("unread"):
        return "unread"
    result = state["intake"]
    if result.to_person:
        return "pass_answer"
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


# a message sent while a person in customer care waits for the customer's answer


def pass_answer_node(state: RunState, runtime: Run) -> dict:
    """the customer's words go to the person who asked, as they wrote them (tokens for personal data): as the answer,
    and the case goes back to them, or beside it, and their question is asked again at the end of the reply. whatever
    else the message says is worked or answered as in any other. a case settled since, after the customer wrote about it
    in another chat, wants no answer: the message is read again without its question."""
    ctx, read = runtime.context, state["intake"]
    waits = conversation.waiting_questions({"pending": pending_of(state), "chips": state.get("pending_chips")})
    asked, held = waits[0], waits[1:]
    if read.scope in ("safety", "legal"):
        return _at_once_beside_the_question(state, runtime, asked, held)
    person, answered = asked["pending"], read.to_person == "answer"
    with ctx.tracer.capability("escalation_ticketing") as span:
        span.set_attribute("hivemind.case_id", person["case_id"])
        span.set_attribute("hivemind.ticket.words", read.to_person)
        if not _given_to(person, answered, state, ctx, span):
            return {"todo": [], **_open(held)}
    passed = Reply(kind="answer_passed_on", text=replies.ANSWER_PASSED_ON, case_id=person["case_id"],
                   case_state=person["back_to"])
    left = held if answered else waits
    if read.issues:  # our own question comes along with them
        said = [Reply(kind="dropped", text=replies.DROPPED_FIRST)] if read.stopped else []
        said += [passed] if answered else []
        for piece in said:
            ctx.out.part_done(piece.text)
        return {"pieces": said + [_asked_again(q["pending"]) for q in left if conversation.by_a_person(q["pending"])],
                **_open(left)}
    if read.stopped:  # it was about our own question, which goes with it
        left = [q for q in left if conversation.by_a_person(q["pending"])]
    reply = passed if answered else Reply(kind="ask_again", text="")
    if read.stopped or not (answered or read.ask_again):
        fixed = _fixed_reply(state)
        reply = reply.model_copy(update={"text": fixed.text + (replies.PART_BREAK + reply.text if answered else ""),
                                         "kind": reply.kind if answered else fixed.kind})
    held_now = conversation.in_turn(left)
    if held_now is not None:
        reply = then_ask(reply, held_now)
        reply.text = reply.text.removeprefix(replies.PART_BREAK)
    about = conversation.by_case(chat_of(state), person["case_id"])
    return {"reply": reply, "worked": [about] if about else []}


def _given_to(person: dict, answered: bool, state: RunState, ctx: RunContext, span) -> bool:
    """the customer's words on the ticket of the person who asked; false when they no longer wait for an answer."""
    try:
        if answered:
            answer_the_person(state, ctx, span, person["case_id"], person["ticket_id"], person["back_to"])
            return True
        ticket = ctx.backend.ticket_event(person["ticket_id"], {
            "type": "customer_followup", "text": words_for_ticket(state, ctx, person["case_id"])})
        if ticket["status"] == "INFO_REQUESTED":
            return True
        detail = f"the ticket is {ticket['status']}"
    except ActionRefused as exc:
        detail = exc.detail
    span.set_attribute("hivemind.case.not_waiting", detail[:200])
    return False


def _open(waits: list[dict]) -> dict:
    """these questions as the open ones, for the rest of the run."""
    held = conversation.in_turn(waits) or {}
    return {"pending": held.get("pending"), "pending_chips": held.get("chips") or []}


def _asked_again(person: dict) -> Reply:
    return Reply(kind="person_asks", text=question_of(person), case_id=person["case_id"],
                 case_state="AWAITING_CUSTOMER", meta={"pending": person})


def _at_once_beside_the_question(state: RunState, runtime: Run, asked: dict, held: list[dict]) -> dict:
    """a safety or legal message instead of the answer: a case of its own first. the person who asked gets the words
    too and their case back, so the customer is not asked the same again now: they ask again if they still need to."""
    ctx, person = runtime.context, asked["pending"]
    update = to_a_person_at_once({**state, "pending": None}, runtime, state["intake"].scope)
    with ctx.tracer.capability("escalation_ticketing") as span:
        span.set_attribute("hivemind.case_id", person["case_id"])
        span.set_attribute("hivemind.ticket.words", "answer")
        try:
            _given_to(person, True, state, ctx, span)
        except BackendError as exc:  # it still waits for an answer
            span.set_attribute("hivemind.ticket.refused", str(exc)[:200])
            held = [asked] + held
    if held:
        reply = update["reply"]
        update["reply"] = reply.model_copy(update={"meta": {**reply.meta, "pending": _open(held)["pending"]}})
    return update


def after_pass_answer(state: RunState) -> str:
    if state.get("reply") is not None:
        return END
    return "triage" if state.get("pieces") else "intake"
