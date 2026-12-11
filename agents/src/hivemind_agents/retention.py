"""how long HiveMind keeps a chat, and erasing a customer's chats on request.

a chat (its transcript, the vault that turns tokens back into values, its cases' saved steps, and its traces in
phoenix) is deleted 90 days after its last message. a chat is kept while one of its cases is still being worked by
HiveMind: a run holds it, an action waits for the business to confirm it, or its ticket path has steps left (a
person has not decided). the clock is the chat's own (when its messages were written), not the business's.

erasing a customer (`hm-agents erase-customer`) deletes all their chats at once, traces first, and deletes nothing
while one of their cases is still being worked. the cases, findings, fact sheets and decision records stay: they hold
tokens, not values, and with the vault gone no token can be turned back. the business's own records (the customer,
orders, payments, photos, tickets) are the business's to keep or erase.
"""

import logging
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING

import httpx

from hivemind_agents.store import ChatStore

if TYPE_CHECKING:
    from hivemind_agents.ticket_graph import Tickets

KEEP_CHATS = timedelta(days=90)
log = logging.getLogger("hivemind_agents")


class TracesNotDeleted(Exception):
    """phoenix did not delete a chat's traces; the chat is kept so the next try can find them."""


@dataclass
class Erased:
    deleted: list[str] = field(default_factory=list)  # conversation ids
    busy: dict[str, list[str]] = field(default_factory=dict)  # conversation id -> its cases still being worked


class Retention:
    def __init__(self, store: ChatStore, tickets: "Tickets | None", traces: httpx.Client | None):
        """`traces`: a client for phoenix's api (its base url), or none when tracing is off."""
        self.store = store
        self.tickets = tickets
        self.traces = traces

    def busy(self, conversation_id: str) -> list[str]:
        cases = self.store.cases_in(conversation_id)
        busy = self.store.busy_cases(cases)
        if self.tickets is not None:
            busy |= {case_id for case_id in cases if self.tickets.unfinished(case_id)}
        return sorted(busy)

    def _delete(self, conversation_id: str) -> None:
        if self.traces is not None:
            answer = self.traces.delete(f"/v1/sessions/{conversation_id}")
            if answer.status_code not in (204, 404):  # 404: no traces, or deleted already
                raise TracesNotDeleted(f"{conversation_id}: phoenix answered {answer.status_code}")
        self.store.forget(conversation_id, self.store.cases_in(conversation_id))

    def forget_quiet_chats(self, older_than: timedelta = KEEP_CHATS) -> int:
        """deletes the chats with no message for `older_than` and no case still being worked; how many."""
        deleted = 0
        for conversation_id in self.store.quiet_chats(older_than):
            if self.busy(conversation_id):
                continue
            try:
                self._delete(conversation_id)
            except (httpx.HTTPError, TracesNotDeleted):
                log.exception("chat %s kept for now: its traces could not be deleted", conversation_id)
                break  # phoenix is not answering: the next round tries again
            deleted += 1
        return deleted

    def erase_customer(self, customer_id: str) -> Erased:
        """deletes every chat of the customer, or none when a case of theirs is still being worked."""
        chats = self.store.chats_of(customer_id)
        busy = {conversation_id: cases for conversation_id in chats if (cases := self.busy(conversation_id))}
        if busy:
            return Erased(busy=busy)
        for conversation_id in chats:
            self._delete(conversation_id)
        return Erased(deleted=chats)


def traces_client(endpoint: str | None) -> httpx.Client | None:
    """phoenix's api, from where traces are sent (".../v1/traces")."""
    if not endpoint:
        return None
    return httpx.Client(base_url=endpoint.removesuffix("/").removesuffix("/v1/traces"), timeout=10.0)
