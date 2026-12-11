"""how long a chat is kept, and erasing a customer's chats: what is deleted, what is kept, and phoenix's part."""

from datetime import datetime, timedelta, timezone

import httpx
import psycopg
import pytest
from psycopg.types.json import Jsonb

from hivemind_agents import settings
from hivemind_agents.capabilities.input_guard import PiiVault, guard
from hivemind_agents.retention import KEEP_CHATS, Retention, traces_client
from hivemind_agents.store import ChatStore

CUSTOMER = "CUST-RETENTION-TEST"  # the chat tables do not point at the business's customers


class FakePhoenix:
    def __init__(self, status: int = 204):
        self.status = status
        self.deleted: list[str] = []

    def client(self) -> httpx.Client:
        def answer(request: httpx.Request) -> httpx.Response:
            assert request.method == "DELETE" and request.url.path.startswith("/v1/sessions/")
            self.deleted.append(request.url.path.removeprefix("/v1/sessions/"))
            return httpx.Response(self.status)
        return httpx.Client(base_url="http://phoenix.test", transport=httpx.MockTransport(answer))


class Waiting:
    def __init__(self, cases: set[str]):
        self.cases = cases

    def unfinished(self, case_id: str) -> bool:
        return case_id in self.cases


def sql(query: str, *args) -> list:
    with psycopg.connect(settings.agent_conninfo()) as conn:
        cur = conn.execute(query, args)
        return cur.fetchall() if cur.description else []


@pytest.fixture
def store(test_db):
    store = ChatStore(settings.agent_conninfo())
    yield store
    for (conversation_id,) in sql("select conversation_id from agent.conversations where customer_id = %s", CUSTOMER):
        store.forget(conversation_id, store.cases_in(conversation_id))


def a_chat(store: ChatStore, case_id: str, days_quiet: float) -> str:
    """a chat with a private detail in it (so a vault row), a case raised in it, quiet for `days_quiet` days."""
    conversation_id = store.create_conversation(CUSTOMER, "SES-RETENTION")
    vault = PiiVault()
    cleaned = guard("call me on 98450 12345, the milk is missing", vault)
    store.add_message(conversation_id, "customer", cleaned.sanitised_text, "message", case_id=case_id)
    store.save_vault(conversation_id, vault)
    store.link_case(case_id, conversation_id)
    sql("update agent.messages set created_at = %s where conversation_id = %s",
        datetime.now(timezone.utc) - timedelta(days=days_quiet), conversation_id)
    return conversation_id


def kept(conversation_id: str) -> dict[str, int]:
    return {table: sql(f"select count(*) from agent.{table} where conversation_id = %s", conversation_id)[0][0]
            for table in ("conversations", "messages", "pii_vault", "case_chats")}


GONE = {"conversations": 0, "messages": 0, "pii_vault": 0, "case_chats": 0}


def test_a_chat_quiet_past_its_time_goes_with_its_vault_and_traces(store):
    phoenix = FakePhoenix()
    old = a_chat(store, "CASE-RET-OLD", days_quiet=KEEP_CHATS.days + 1)
    recent = a_chat(store, "CASE-RET-NEW", days_quiet=KEEP_CHATS.days - 1)
    assert kept(old)["pii_vault"] == 1
    sql("insert into agent.case_leases (case_id, holder, fence, expires_at) values (%s, 'x', 1, %s)",
        "CASE-RET-OLD", datetime.now(timezone.utc) - timedelta(days=1))  # a lease let go long ago
    Retention(store, None, phoenix.client()).forget_quiet_chats()
    assert kept(old) == GONE and phoenix.deleted == [old]
    assert sql("select count(*) from agent.case_leases where case_id = 'CASE-RET-OLD'")[0][0] == 0
    assert kept(recent) == {"conversations": 1, "messages": 2, "pii_vault": 1, "case_chats": 1}  # welcome + message


@pytest.mark.parametrize("working", ["lease", "action", "ticket"])
def test_a_chat_is_kept_while_hivemind_still_works_one_of_its_cases(store, working):
    phoenix = FakePhoenix()
    old = a_chat(store, "CASE-RET-BUSY", days_quiet=KEEP_CHATS.days + 30)
    tickets = None
    if working == "lease":
        sql("insert into agent.case_leases (case_id, holder, fence, expires_at) values (%s, 'x', 1, %s)",
            "CASE-RET-BUSY", datetime.now(timezone.utc) + timedelta(minutes=2))
    elif working == "action":
        sql("insert into agent.unconfirmed_actions (case_id, conversation_id, operation, key, body, fence, created_at) "
            "values ('CASE-RET-BUSY', %s, 'refund', 'k-ret', %s, 1, now())", old, Jsonb({}))
    else:
        tickets = Waiting({"CASE-RET-BUSY"})  # a person has not decided
    retention = Retention(store, tickets, phoenix.client())
    assert retention.forget_quiet_chats() == 0 and kept(old)["messages"] == 2 and phoenix.deleted == []
    erased = retention.erase_customer(CUSTOMER)
    assert erased.deleted == [] and erased.busy == {old: ["CASE-RET-BUSY"]} and kept(old)["messages"] == 2
    sql("delete from agent.case_leases where case_id = 'CASE-RET-BUSY'")


def test_a_chat_is_kept_when_phoenix_does_not_delete_its_traces(store):
    old = a_chat(store, "CASE-RET-DOWN", days_quiet=KEEP_CHATS.days + 1)
    assert Retention(store, None, FakePhoenix(status=503).client()).forget_quiet_chats() == 0
    assert kept(old)["pii_vault"] == 1
    gone_already = FakePhoenix(status=404)  # no traces, or deleted by an earlier try
    assert Retention(store, None, gone_already.client()).forget_quiet_chats() >= 1 and kept(old) == GONE


def test_erasing_a_customer_deletes_all_their_chats_at_once(store):
    phoenix = FakePhoenix()
    first = a_chat(store, "CASE-RET-A", days_quiet=1)
    second = a_chat(store, "CASE-RET-B", days_quiet=0)
    erased = Retention(store, None, phoenix.client()).erase_customer(CUSTOMER)
    assert erased.deleted == [first, second] and erased.busy == {}
    assert kept(first) == GONE and kept(second) == GONE and phoenix.deleted == [first, second]
    assert Retention(store, None, phoenix.client()).erase_customer(CUSTOMER).deleted == []  # again: nothing left


def test_with_tracing_off_only_the_chat_is_deleted(store):
    old = a_chat(store, "CASE-RET-OFF", days_quiet=KEEP_CHATS.days + 1)
    assert traces_client(None) is None
    Retention(store, None, None).forget_quiet_chats()
    assert kept(old) == GONE


def test_phoenix_is_reached_where_traces_are_sent():
    assert str(traces_client("http://127.0.0.1:6006/v1/traces").base_url) == "http://127.0.0.1:6006"


def test_a_case_with_no_ticket_path_is_not_unfinished(service):
    assert service.deps.tickets.unfinished("CASE-RET-NONE") is False


def test_a_case_waiting_for_a_person_keeps_its_chat_on_the_real_ticket_path(chat_as, data, model, rows, service):
    from test_tickets_in_the_graph import ring_claim, ticket_of

    chat, done, fault, _ = ring_claim(chat_as, data, model)
    case_id = done["message"]["case_id"]
    assert service.deps.tickets.waiting(case_id)["ticket_id"] == ticket_of(rows, case_id)["ticket_id"]
    assert service.deps.tickets.unfinished(case_id) is True
    phoenix = FakePhoenix()
    erased = Retention(service.deps.store, service.deps.tickets, phoenix.client()).erase_customer(fault["customer_id"])
    assert erased.deleted == [] and case_id in erased.busy[chat.conversation_id] and phoenix.deleted == []
    assert sql("select count(*) from agent.messages where conversation_id = %s", chat.conversation_id)[0][0] > 0
