"""how each message ran, read from its own trace spans: every part with when it started and its seconds, and every
AI call with its job, the model that answered, tokens, seconds and why a backup answered.

a span processor keeps the notes of runs still going in this process's memory; the answer is saved with them in its
own row (`meta.ran`), and the notes are dropped when the run ends. the customer never sees them. a fault in here is
logged and never reaches the chat: the answer is then saved without notes.
"""

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor
from opentelemetry.trace import StatusCode

RUN = "case_run"  # the name of a run's outer span (Tracer.run)
KEEP_RUNS = 200  # runs still going at once; a run that never ends is dropped once this many start after it
log = logging.getLogger("hivemind_agents")


def _seconds(ns: int) -> float:
    return round(ns / 1e9, 2)


class RunNotes(SpanProcessor):
    def __init__(self, keep: int = KEEP_RUNS):
        self._keep = keep
        self._runs: OrderedDict[int, dict] = OrderedDict()  # by trace id, oldest first
        self._lock = threading.Lock()

    def on_start(self, span, parent_context=None) -> None:
        try:
            with self._lock:
                self._begin(span)
        except Exception:  # noqa: BLE001 - the notes must never break a chat
            log.exception("the run notes could not keep the start of a step")

    def on_end(self, span: ReadableSpan) -> None:
        try:
            with self._lock:
                self._finish(span)
        except Exception:  # noqa: BLE001
            log.exception("the run notes could not keep the end of a step")

    def _begin(self, span) -> None:
        trace_id = span.context.trace_id
        run = self._runs.get(trace_id)
        if run is None:
            if span.name == RUN and span.parent is None:
                self._runs[trace_id] = {"t0": span.start_time, "parts": {}, "calls": []}
                while len(self._runs) > self._keep:
                    self._runs.popitem(last=False)
            return
        if span.name == RUN or span.name.startswith(("chat ", "execute_tool ")):
            return  # a run inside this one (a ticket's) is part of it; calls are kept when they end
        run["parts"][span.context.span_id] = [span.name, _seconds((span.start_time or run["t0"]) - run["t0"]), None]

    def _finish(self, span: ReadableSpan) -> None:
        run = self._runs.get(span.context.trace_id)
        if run is None:
            return
        if span.name == RUN and span.parent is None:
            del self._runs[span.context.trace_id]
            return
        started, ended = span.start_time or 0, span.end_time or 0
        if span.name.startswith("chat "):
            a: Mapping[str, Any] = span.attributes or {}
            failed = span.status.status_code is StatusCode.ERROR
            call = {"job": a.get("hivemind.job"), "model": None if failed else a.get("hivemind.answered_model"),
                    "tokens": int(a.get("llm.token_count.prompt") or 0) + int(a.get("llm.token_count.completion") or 0),
                    "at": _seconds(started - run["t0"]), "s": _seconds(ended - started)}
            if a.get("hivemind.moves"):
                call["moves"] = [move.split("|", 1) for move in a["hivemind.moves"]]  # [model that stopped, why]
            if a.get("hivemind.invalid_output"):
                call["invalid"] = True
            run["calls"].append(call)
            return
        part = run["parts"].get(span.context.span_id)
        if part is not None:
            part[2] = _seconds(ended - started)

    def ran(self, trace_id: int) -> dict | None:
        """the notes of a run still going, so far: seconds since it started, its parts ([name, started at, seconds;
        none while it goes on]) and its AI calls. none for a run not seen, or on any fault."""
        try:
            with self._lock:
                run = self._runs.get(trace_id)
                if run is None:
                    return None
                return {"s": _seconds(time.time_ns() - run["t0"]), "parts": [list(p) for p in run["parts"].values()],
                        "calls": [dict(c) for c in run["calls"]]}
        except Exception:  # noqa: BLE001
            log.exception("the run notes could not be read")
            return None

    def going(self) -> list[dict]:
        """the runs still going, oldest first: their seconds so far, and the part at work (the latest started that
        has not ended)."""
        try:
            with self._lock:
                now = time.time_ns()
                return [{"s": _seconds(now - run["t0"]),
                         "part": next((p[0] for p in reversed(run["parts"].values()) if p[2] is None), None)}
                        for run in self._runs.values()]
        except Exception:  # noqa: BLE001
            log.exception("the run notes could not be read")
            return []

    def current(self) -> dict | None:
        """the notes of the run the caller is in."""
        try:
            return self.ran(trace.get_current_span().get_span_context().trace_id)
        except Exception:  # noqa: BLE001
            log.exception("the run notes could not be read")
            return None
