"""what the live map shows: the parts each message really went through, read from the run's own trace spans.

a span processor beside the trace exporter keeps the parts of the last runs in this process's memory, with what each
recorded; live_steps.py puts them into words. nothing is written to the database and nothing is asked of a model, so
watching a chat changes nothing about it, and a restart forgets the runs. a fault in here is logged and never
reaches the chat.

a story is one customer message and all that came of it: its own run, the one that puts its ticket in better words, the
run that carries a person's decision on one of its cases later, and a run the sweep makes for it. the map shows the risk
check, which a customer is never told of, so the api gives stories out only for the panel key.
"""

import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor
from opentelemetry.trace import StatusCode

from hivemind_agents import live_steps
from hivemind_agents.live_steps import PartRun, RunSeen

RUN = "case_run"  # the name of a run's outer span (Tracer.run)
KEEP_RUNS = 100
KEEP_NS = 24 * 3600 * 10**9  # a run older than a day is dropped when the next one starts
log = logging.getLogger("hivemind_agents")


@dataclass
class _Run:
    root: Any                         # the run's outer span: its attributes are read when the run is shown
    started: int                      # nanoseconds
    ended: int | None = None
    failed: bool = False              # it broke off with no reply
    parts: list[PartRun] = field(default_factory=list)
    inside: dict[int, PartRun | None] = field(default_factory=dict)  # span id -> the part it belongs to

    def get(self, key: str) -> Any:
        return (self.root.attributes or {}).get(key)

    def case_ids(self) -> set[str]:
        found = {p.get("hivemind.case_id") for p in self.parts} | {self.get("hivemind.case_id")}
        return {case_id for case_id in found if case_id}


class LiveMap(SpanProcessor):
    """add it to the tracer's provider; `stories` gives one chat's runs as the map shows them."""

    def __init__(self, keep: int = KEEP_RUNS):
        self._keep = keep
        self._runs: OrderedDict[int, _Run] = OrderedDict()  # by trace id, oldest first
        self._lock = threading.Lock()

    # recording

    def on_start(self, span, parent_context=None) -> None:
        try:
            with self._lock:
                self._begin(span)
        except Exception:  # noqa: BLE001 - the map must never break a chat
            log.exception("the live map could not keep the start of a step")

    def on_end(self, span: ReadableSpan) -> None:
        try:
            with self._lock:
                self._finish(span)
        except Exception:  # noqa: BLE001
            log.exception("the live map could not keep the end of a step")

    def _begin(self, span) -> None:
        trace_id, span_id = span.context.trace_id, span.context.span_id
        run = self._runs.get(trace_id)
        if run is None:
            if span.name != RUN or span.parent is not None:
                return  # a read outside any run, such as a photo going up
            self._runs[trace_id] = run = _Run(root=span, started=span.start_time)
            run.inside[span_id] = None
            oldest = next(iter(self._runs.values()))
            while len(self._runs) > self._keep or span.start_time - oldest.started > KEEP_NS:
                self._runs.popitem(last=False)
                oldest = next(iter(self._runs.values()))
            return
        owner = run.inside.get(span.parent.span_id) if span.parent is not None else None
        if span.name.startswith("execute_tool "):
            if owner is not None:
                owner.tools.append(span.name.removeprefix("execute_tool "))
        elif span.name.startswith("chat "):
            if owner is not None:
                owner.asked += 1
        elif span.name != RUN:  # a part; a run opened inside this one (a ticket's) is part of it
            owner = PartRun(name=span.name, started=span.start_time)
            run.parts.append(owner)
        run.inside[span_id] = owner

    def _finish(self, span: ReadableSpan) -> None:
        run = self._runs.get(span.context.trace_id)
        if run is None:
            return
        if span.context.span_id == run.root.context.span_id:
            run.root, run.ended, run.failed = span, span.end_time, span.status.status_code is StatusCode.ERROR
            run.inside.clear()
            return
        part = run.inside.get(span.context.span_id)
        if part is None:
            return
        failed = span.status.status_code is StatusCode.ERROR
        if span.name.startswith("chat "):
            part.answered += not failed
        elif span.name == part.name:
            part.attributes = dict(span.attributes or {})
            part.failed, part.ended = failed, span.end_time

    # showing

    def forget(self, conversation_ids: set[str]) -> None:
        """drops the runs of chats that were deleted."""
        with self._lock:
            for trace_id in [t for t, run in self._runs.items() if run.get("session.id") in conversation_ids]:
                del self._runs[trace_id]

    def stories(self, conversation_id: str) -> list[dict]:
        """the chat's messages whose runs this process has seen, oldest first, each with its steps so far."""
        with self._lock:
            runs = [(run, [p.copy() for p in run.parts]) for run in self._runs.values()
                    if run.get("session.id") == conversation_id]
            runs.sort(key=lambda pair: pair[0].started)
            stories: list[_Story] = []
            for run, parts in runs:
                message_id = run.get("hivemind.client_msg_id")
                before = next((s for s in reversed(stories) if (message_id and s.message_id == message_id)
                               or (not message_id and s.cases & run.case_ids())), None)
                if before is None:
                    if not message_id:
                        continue  # a decision on a case whose message this process has not seen
                    before = _Story(message_id)
                    stories.append(before)
                before.add(run, parts)
        return [story.shown({c for later in stories[n + 1:] for c in later.cases}) for n, story in enumerate(stories)]


class _Story:
    def __init__(self, message_id: str):
        self.message_id = message_id
        self.cases: set[str] = set()
        self.runs: list[RunSeen] = []
        self.took_ms: int | None = None  # from the message to its reply

    def add(self, run: _Run, parts: list[PartRun]) -> None:
        self.cases |= run.case_ids()
        kind = run.get("hivemind.reply.kind")
        if self.took_ms is None and kind and run.ended:
            self.took_ms = (run.ended - run.started) // 1_000_000
        self.runs.append(RunSeen(parts=parts, running=run.ended is None, reply_kind=kind, failed=run.failed,
                                 rewords=bool(run.get("hivemind.ticket.rewords")),
                                 trouble=run.get("hivemind.trouble") is not None, case_id=run.get("hivemind.case_id"),
                                 ticket_error=run.get("hivemind.ticket.error") is not None))

    def shown(self, moved_on: set[str]) -> dict:
        steps, waits = live_steps.tell(self.runs, moved_on)
        running = any(run.running and not run.rewords for run in self.runs)
        return {"message_id": self.message_id, "running": running, "waits": waits, "took_ms": self.took_ms,
                "asked": sum(p.asked for run in self.runs for p in run.parts), "steps": steps}
