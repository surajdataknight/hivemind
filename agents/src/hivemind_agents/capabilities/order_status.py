"""the "where is my order" short path: reads the order and its delivery trip, answers from a template. no model.

an order that came late is told with how late it was, that we are sorry, and what held it up when the records show
it: the store (packing took long) or the delivery (the partner stood still on the way)."""

from datetime import datetime

from hivemind_agents.backend_client import BackendClient
from hivemind_agents.capabilities.delivery_investigator import longest_stop
from hivemind_agents.wording import minutes_between, when

LIVE = ("PLACED", "CONFIRMED", "PACKING", "PACKED", "OUT_FOR_DELIVERY")
# what held a late order up: packing this long, or a stop this long on the way, that makes up half the delay. in the
# generated data a usual order is packed in under 6 minutes and its partner stands still for 1 at most
LONG_PACKING_MIN = 10
LONG_STOP_MIN = 8


def _time(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value.replace("Z", "+00:00")) if value else None


def held_up(order: dict, trip: dict | None, late_by: int) -> tuple[str, int] | None:
    """("store" or "delivery", the minutes it took there), or None when the records do not show what held it up."""
    reached = {row["status"]: _time(row["at"]) for row in order.get("status_history") or []}
    packing = (minutes_between(reached["PACKING"], reached["PACKED"])
               if "PACKING" in reached and "PACKED" in reached else 0)
    stop = longest_stop((trip or {}).get("gps_points") or [])
    stopped = stop[0] if stop else 0
    if stopped >= LONG_STOP_MIN and 2 * stopped >= late_by and stopped >= packing:
        return "delivery", stopped
    if packing >= LONG_PACKING_MIN and 2 * packing >= late_by:
        return "store", packing
    return None


def _cause(held: tuple[str, int] | None) -> str:
    if held is None:
        return "The records don't show what held it up."
    where, minutes = held
    if where == "store":
        return f"It was held up at the store, where packing took about {minutes} minutes."
    return f"It was held up on the way: the delivery stood still for about {minutes} minutes."


def order_status(order_id: str, backend: BackendClient, why: bool = False, told: bool = False) -> tuple[str, dict]:
    """(the reply text, what it was built from). `why`: the customer asks the reason; `told`: this chat already said
    how late the order was and why, so the same line is not said again."""
    order = backend.order(order_id)
    trip = backend.trip(order_id)
    now = _time(backend.clock()["now"])
    status = order["status"]
    due = _time(trip["eta_at"]) if trip else _time(order["promised_by"])
    late_by = minutes_between(due, now) if status in LIVE and now > due else 0
    facts = {"order_id": order_id, "status": status, "due_by": due.isoformat(), "late_by_min": late_by,
             "evidence_refs": [order["evidence_id"]] + ([trip["evidence_id"]] if trip else [])}

    if status in ("PLACED", "CONFIRMED"):
        text = f"Your order {order_id} is confirmed and the store will start packing it shortly."
    elif status == "PACKING":
        text = f"Your order {order_id} is being packed at the store right now."
    elif status == "PACKED":
        text = f"Your order {order_id} is packed and waiting for a delivery partner to pick it up."
    elif status == "OUT_FOR_DELIVERY":
        picked_up = _time(trip["picked_up_at"]) if trip else None
        text = f"Your order {order_id} is on its way."
        if picked_up:
            text = f"Your order {order_id} is on its way: the delivery partner picked it up at {when(picked_up, now)}."
    elif status == "DELIVERED":
        delivered = _time(order["delivered_at"])
        facts["delivered_at"] = delivered.isoformat()
        due = _time(order["promised_by"])
        facts["due_by"] = due.isoformat()
        late_by = facts["late_by_min"] = minutes_between(due, delivered)
        text = f"Your order {order_id} was delivered at {when(delivered, now)}"
        if not late_by:
            return text + (f", in time: it was due by {when(due, now)}." if why else "."), facts
        held = held_up(order, trip, late_by)
        facts["late_cause"] = held[0] if held else None
        minutes = f"{late_by} minute{'s' if late_by != 1 else ''}"
        if why and told:
            return (f"I'm sorry, the records show nothing more than this about order {order_id}. It came about "
                    f"{minutes} late. {_cause(held)}"), facts
        return (f"{text}. It was due by {when(due, now)}, so it came about {minutes} late. I'm sorry it was late. "
                f"{_cause(held)}"), facts
    elif status == "CANCELLED":
        cancelled = _time(order["cancelled_at"])
        facts["cancelled_at"] = cancelled.isoformat()
        return f"Your order {order_id} was cancelled at {when(cancelled, now)}, so it will not be delivered.", facts
    else:  # PARTIALLY_FULFILLED
        return (f"Your order {order_id} was delivered in part: at least one item was not available at the "
                "store."), facts

    if late_by:
        text += (f" It was due by {when(due, now)} and is running about {late_by} "
                 f"minute{'s' if late_by != 1 else ''} late. I'm sorry for the wait.")
        if status in ("PACKED", "OUT_FOR_DELIVERY"):  # before that, the status says it: the store is not done
            held = held_up(order, trip, late_by)
            facts["late_cause"] = held[0] if held else None
            text += f" {_cause(held)}" if held or why else ""
    else:
        text += f" It should reach you by {when(due, now)}."
    return text, facts
