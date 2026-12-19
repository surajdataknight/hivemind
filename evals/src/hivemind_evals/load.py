"""load: "where is my order" from several chats at once, the path the rules read with no model (the target: p50 and
p95 under 2 s, as the input guard's local models read every message on the cpu). nothing is sent anywhere: the
models are replaced by one that refuses and counts, so a message the rules did not read shows as a model call, not
a send.

as many chats at once as the chat screen lets run (limits.RUNNING_AT_ONCE), each its own customer, each message timed
from send to reply; the input guard's two local models run as they do in use when given.
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from psycopg.rows import dict_row

from hivemind_agents import settings, tracing
from hivemind_agents.limits import RUNNING_AT_ONCE
from hivemind_agents.llm import ModelRouter
from hivemind_backend import db
from hivemind_evals import harness

MESSAGES = 20  # per chat


class Refusing:
    """a provider that answers nothing: each call counted, then refused (no send)."""

    def __init__(self):
        self.calls = 0
        self._lock = threading.Lock()

    def generate(self, *args, **kwargs):
        with self._lock:
            self.calls += 1
        raise RuntimeError("load run: no model may be asked")

    def stream(self, *args, **kwargs):
        with self._lock:
            self.calls += 1
        raise RuntimeError("load run: no model may be asked")


def _pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 3)


def run(seed: int = 42, at_once: int = RUNNING_AT_ONCE, messages: int = MESSAGES, finder=None,
        dbname: str = harness.EVAL_DB) -> dict:
    harness.prepare(dbname, seed)
    with db.connect("eval", dbname=dbname, row_factory=dict_row) as conn:
        live = conn.execute("select order_id, customer_id from orders.orders where status <> all(%s) "
                            "order by order_id", (["DELIVERED", "CANCELLED", "PARTIALLY_FULFILLED"],)).fetchall()
    if not live:
        raise RuntimeError(f"seed {seed} has no live order to ask about")
    refusing = Refusing()
    llm = ModelRouter(settings.load_models(), tracing.Tracer(tracing.make_provider(None)),
                      {"google": lambda: refusing, "groq": lambda: refusing}, busy_waits=(), sleep=lambda s: None)
    shop = harness.business(dbname)
    service = harness.make_service(shop, llm, finder=finder)
    times: list[float] = []
    kinds: dict[str, int] = {}
    lock = threading.Lock()

    def one_chat(n: int) -> None:
        order = live[n % len(live)]
        token = shop.post("/v1/identity/sessions", json={"customer_id": order["customer_id"]}).json()["session_token"]
        conversation = service.start_conversation(token)["conversation_id"]
        for _ in range(messages):
            started = time.monotonic()
            done = service.handle_message(token, conversation, f"Where is my order {order['order_id']}?",
                                          uuid4().hex, None, lambda event: None)
            took = time.monotonic() - started
            with lock:
                times.append(took)
                kind = done["message"]["kind"]
                kinds[kind] = kinds.get(kind, 0) + 1

    started = time.monotonic()
    try:
        with ThreadPoolExecutor(at_once) as pool:
            list(pool.map(one_chat, range(at_once)))
    finally:
        harness.close_service(service)
    wall = time.monotonic() - started
    return {"seed": seed, "at_once": at_once, "messages": len(times), "reply_kinds": kinds,
            "p50": _pct(times, 0.5), "p95": _pct(times, 0.95), "max": round(max(times), 3),
            "per_second": round(len(times) / wall, 2), "model_calls": refusing.calls,
            "pii_models": finder is not None}
