"""the outbox relay, hivemind's side (m9): reads the business's events in order and acts on the two
that concern a case waiting on someone else.

- `ticket.updated`: the executive decided; the paused case is resumed with the decision (ticket_graph).
- `refund.settled`: the payment gateway completed a refund to a card; the customer is told in the case's chat.

polling only: the business writes each event in the same database step as the change, and hivemind asks for the
events after the last one it carried, with its service token, every few seconds (no listen/notify across the api
wall). the position is kept after each event; an event read twice is carried once (the paused case keeps the events
it carried; a chat message keeps its event id).
"""

import logging
import threading

from hivemind_agents import replies
from hivemind_agents.backend_client import BackendClient, BackendError
from hivemind_agents.ticket_graph import Tickets, TicketState

INTERVAL_S = 2.0
BATCH = 50
log = logging.getLogger("hivemind_agents")


class Relay:
    def __init__(self, tickets: Tickets, interval_s: float = INTERVAL_S):
        self.tickets = tickets
        self.ctx = tickets.ctx
        self.interval_s = interval_s

    def _backend(self) -> BackendClient:
        return BackendClient(self.ctx.http, self.ctx.verifier.mint_service_token(), self.ctx.tracer)

    def poll_once(self) -> int:
        """carries every event not carried yet; the number carried."""
        store = self.ctx.store
        carried = 0
        while True:
            after = store.relay_position()
            events = self._backend().events(after, BATCH)["events"]
            for event in events:
                self.carry(event)
                store.keep_relay_position(event["seq"])
                carried += 1
            if len(events) < BATCH:
                return carried

    def carry(self, event: dict) -> None:
        if event["type"] == "ticket.updated":
            self.tickets.resume(event["data"]["case_id"], event)
        elif event["type"] == "refund.settled":
            self._settled(event)

    def _settled(self, event: dict) -> None:
        data = event["data"]
        chat = self.ctx.store.chat_of(data["case_id"]) if data.get("case_id") else None
        if chat is None or self.ctx.store.told(chat["conversation_id"], event["id"]):
            return  # a refund no chat is waiting on, or told already
        state: TicketState = {"case_id": data["case_id"], "conversation_id": chat["conversation_id"], "event": event}
        self.ctx.tell(state, replies.refund_settled(data["order_id"], data["amount_paise"]), "refund_settled",
                      {"settled": True}, {"refund_id": data["refund_id"]})

    def run(self, stop: threading.Event) -> None:
        """polls until stopped; a business that does not answer, or an event that could not be carried, is tried
        again at the next turn (the position stays before it)."""
        while not stop.is_set():
            try:
                self.poll_once()
            except BackendError:
                pass
            except Exception:  # noqa: BLE001 - the relay must outlive one bad event
                log.exception("the relay could not carry an event; trying again in %.0f s", self.interval_s)
            stop.wait(self.interval_s)
