"""the chat memory in postgres (agent schema): conversations, the transcript, and the pii vault.

the transcript holds the token form of every message (<PHONE_1>, never the number). the vault maps tokens back
and is read only here, to show a customer their own words.
"""

from datetime import datetime, timedelta, UTC
from typing import Any
from uuid import uuid4

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from hivemind_agents import conversation, replies
from hivemind_agents.capabilities.input_guard import PiiVault
from hivemind_agents.contracts import ChatState, Problem, Turn

Conn = psycopg.Connection[dict[str, Any]]  # rows come as dicts

# what a person's decision changes in a problem, as the chat where it was written keeps it
DECIDED = ("stands", "ticket_id", "amount_paise", "paid_to", "settled", "reason")


class ChatStore:
    def __init__(self, conninfo: str):
        self.conninfo = conninfo

    def _connect(self) -> Conn:
        return psycopg.connect(self.conninfo, row_factory=dict_row)

    def create_conversation(self, customer_id: str, session_id: str) -> str:
        """a new chat, opened with the welcome that says hivemind is an ai."""
        conversation_id = "conv_" + uuid4().hex[:20]
        now = datetime.now(UTC)
        with self._connect() as conn:
            conn.execute(
                "insert into agent.conversations (conversation_id, customer_id, session_id, started_at) "
                "values (%s, %s, %s, %s)", (conversation_id, customer_id, session_id, now))
            conn.execute(
                "insert into agent.messages (conversation_id, seq, role, text, kind, created_at) "
                "values (%s, 1, 'assistant', %s, 'welcome', %s)", (conversation_id, replies.WELCOME, now))
        return conversation_id

    def owner(self, conversation_id: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute("select customer_id from agent.conversations where conversation_id = %s",
                               (conversation_id,)).fetchone()
        return row["customer_id"] if row else None

    def messages(self, conversation_id: str) -> list[dict]:
        with self._connect() as conn:
            return conn.execute(
                "select seq, role, text, kind, case_id, client_msg_id, meta, created_at from agent.messages "
                "where conversation_id = %s order by seq", (conversation_id,)).fetchall()

    def recent_turns(self, conversation_id: str, limit: int, before: int | None = None) -> list[Turn]:
        """the last turns, or the last ones before message `before`."""
        with self._connect() as conn:
            rows = conn.execute(
                "select role, text from agent.messages where conversation_id = %s and seq < %s "
                "order by seq desc limit %s", (conversation_id, before or 2**31 - 1, limit)).fetchall()
        return [Turn(role=r["role"], text=r["text"]) for r in reversed(rows)]

    def last_assistant_meta(self, conversation_id: str, before: int | None = None) -> dict:
        """what hivemind's last message kept, the question it asked included. a customer's message after it that got
        no reply (its run was cut off) answered nothing: the question still waits."""
        with self._connect() as conn:
            return self._last_meta(conn, conversation_id, before)

    @staticmethod
    def _last_meta(conn: Conn, conversation_id: str, before: int | None = None) -> dict:
        row = conn.execute(
            "select meta from agent.messages where conversation_id = %s and role = 'assistant' and seq < %s "
            "order by seq desc limit 1", (conversation_id, before or 2**31 - 1)).fetchone()
        return row["meta"] if row else {}

    def chat_state(self, conversation_id: str, before: int | None = None) -> ChatState:
        """what the chat is about (conversation.py), as the last reply kept it, or the last one before message
        `before`. a case it shows with a person is read from the chat where the case was last raised, where the
        person's decision is written: with two chats open, "any update?" in this one says what the person decided."""
        with self._connect() as conn:
            chat = self._chat_state(conn, conversation_id, before)
            problems = [self._as_decided(conn, conversation_id, p) for p in chat.problems]
            return chat.model_copy(update={"problems": problems}) if problems != chat.problems else chat

    def _as_decided(self, conn: Conn, conversation_id: str, problem: Problem) -> Problem:
        if problem.stands != "with_a_person" or not problem.case_id:
            return problem
        row = conn.execute("select conversation_id from agent.case_chats where case_id = %s",
                           (problem.case_id,)).fetchone()
        if row is None or row["conversation_id"] == conversation_id:
            return problem
        there = conversation.by_case(self._chat_state(conn, row["conversation_id"]), problem.case_id)
        if there is None or there.stands == "with_a_person":
            return problem
        return problem.model_copy(update={k: getattr(there, k) for k in DECIDED})

    @staticmethod
    def _chat_state(conn: Conn, conversation_id: str, before: int | None = None) -> ChatState:
        row = conn.execute(
            "select meta -> 'state' as state from agent.messages where conversation_id = %s and role = 'assistant' "
            "and meta ? 'state' and seq < %s order by seq desc limit 1",
            (conversation_id, before or 2**31 - 1)).fetchone()
        return ChatState.model_validate(row["state"]) if row else ChatState()

    def tell(self, conversation_id: str, case_id: str, text: str, kind: str, meta: dict, news: dict) -> dict:
        """a message hivemind writes later about a case: a person's decision, a refund settled. `news`: how the case
        stands now, for the chat's state."""
        with self._connect() as conn:
            meta = self._carried_on(conn, conversation_id, case_id, meta, news)
            return self._insert_message(conn, conversation_id, "assistant", text, kind, case_id, None, meta)

    def _carried_on(self, conn: Conn, conversation_id: str, case_id: str, meta: dict,
                    news: dict) -> dict:
        """the meta of a message written later: the chat's state with the news in it, and the question the chat's
        last message asked, which still waits for its answer (after this message's own, when a person asks one)."""
        last = self._last_meta(conn, conversation_id)
        if last.get("pending"):
            open_ = {"pending": last["pending"], "chips": last.get("chips", [])}
            meta = {**meta, "pending": conversation.asked_first(meta["pending"], open_)} if meta.get("pending") else {
                **meta, **open_}
        state = conversation.later(self._chat_state(conn, conversation_id), case_id, news)
        return {**meta, "state": state.model_dump(mode="json", exclude_defaults=True)} if state.problems else meta

    def started_by(self, conversation_id: str) -> tuple[str, str]:
        """the customer and the session that started the chat."""
        with self._connect() as conn:
            row = conn.execute("select customer_id, session_id from agent.conversations where conversation_id = %s",
                               (conversation_id,)).fetchone()
        assert row is not None  # asked only for a chat that has messages
        return row["customer_id"], row["session_id"]

    def message(self, conversation_id: str, seq: int) -> dict | None:
        with self._connect() as conn:
            return conn.execute(
                "select seq, role, text, kind, case_id, client_msg_id, meta, created_at from agent.messages "
                "where conversation_id = %s and seq = %s", (conversation_id, seq)).fetchone()

    # a customer's message whose run was cut off (its process died) has no reply: the sweep runs it again

    def unanswered(self, older_than: timedelta, within: timedelta) -> list[tuple[str, int]]:
        """(chat, seq) of each customer message with no reply, oldest first: written more than `older_than` ago
        (the run that kept it is over) and less than `within`; not run again yet; no case held by a run of its chat;
        and the customer has had no answer since but "already looking into this"."""
        with self._connect() as conn:
            rows = conn.execute(
                "select m.conversation_id, m.seq from agent.messages m where m.role = 'customer' "
                "and m.created_at < now() - %s and m.created_at > now() - %s and not (m.meta ? 'run_again') "
                "and not exists (select 1 from agent.messages r where r.conversation_id = m.conversation_id "
                "  and r.role = 'assistant' and (r.meta ->> 'reply_to')::int = m.seq) "
                "and not exists (select 1 from agent.messages r where r.conversation_id = m.conversation_id "
                "  and r.role = 'assistant' and (r.meta ->> 'reply_to')::int > m.seq and r.kind <> 'case_busy') "
                "and not exists (select 1 from agent.case_leases l where l.holder like m.conversation_id || ':%%' "
                "  and l.expires_at > now()) "
                "order by m.created_at", (older_than, within)).fetchall()
        return [(r["conversation_id"], r["seq"]) for r in rows]

    def mark_run_again(self, conversation_id: str, seq: int) -> None:
        """kept before the message runs again, so it runs again once at most."""
        with self._connect() as conn:
            conn.execute("update agent.messages set meta = meta || %s where conversation_id = %s and seq = %s",
                         (Jsonb({"run_again": datetime.now(UTC).isoformat()}), conversation_id, seq))

    def add_calls(self, conversation_id: str, seq: int, calls: int, tokens: int, made: list[dict]) -> None:
        """model calls made for a message once its reply was kept (its ticket's words), added to the reply's own."""
        with self._connect() as conn:
            conn.execute(
                "update agent.messages set meta = jsonb_set(meta || jsonb_build_object('llm_calls', "
                "(meta ->> 'llm_calls')::int + %s, 'llm_tokens', (meta ->> 'llm_tokens')::int + %s), '{ran,calls}', "
                "coalesce(meta #> '{ran,calls}', '[]') || %s) where conversation_id = %s and seq = %s",
                (calls, tokens, Jsonb(made), conversation_id, seq))

    def find_submit(self, conversation_id: str, client_msg_id: str) -> tuple[int, dict | None] | None:
        """an earlier submit of the same message: (its seq, the reply to it if there is one yet)."""
        with self._connect() as conn:
            sent = conn.execute(
                "select seq from agent.messages where conversation_id = %s and client_msg_id = %s",
                (conversation_id, client_msg_id)).fetchone()
            if sent is None:
                return None
            reply = conn.execute(
                "select seq, role, text, kind, case_id, meta, created_at from agent.messages "
                "where conversation_id = %s and role = 'assistant' and (meta ->> 'reply_to')::int = %s",
                (conversation_id, sent["seq"])).fetchone()
        return sent["seq"], reply

    def add_message(self, conversation_id: str, role: str, text: str, kind: str, *, case_id: str | None = None,
                    client_msg_id: str | None = None, meta: dict[str, Any] | None = None) -> dict:
        with self._connect() as conn:
            return self._insert_message(conn, conversation_id, role, text, kind, case_id, client_msg_id, meta)

    @staticmethod
    def _insert_message(conn: Conn, conversation_id: str, role: str, text: str, kind: str,
                        case_id: str | None, client_msg_id: str | None, meta: dict[str, Any] | None) -> dict:
        # the conversation row is the lock: two writers cannot take the same seq
        conn.execute("select 1 from agent.conversations where conversation_id = %s for update", (conversation_id,))
        row = conn.execute(
            "insert into agent.messages (conversation_id, seq, role, text, kind, case_id, client_msg_id, meta, "
            "created_at) select %s, coalesce(max(seq), 0) + 1, %s, %s, %s, %s, %s, %s, %s from agent.messages "
            "where conversation_id = %s returning seq, role, text, kind, case_id, client_msg_id, meta, created_at",
            (conversation_id, role, text, kind, case_id, client_msg_id, Jsonb(meta or {}),
             datetime.now(UTC), conversation_id)).fetchone()
        assert row is not None  # what `returning` gives
        return row

    # an action the business did not confirm (kept by the run, case_store.py): the sweep sends it again

    def unconfirmed(self, within: timedelta) -> list[dict]:
        """the actions not settled yet, kept less than `within` ago, oldest first."""
        with self._connect() as conn:
            return conn.execute(
                "select case_id, conversation_id, message_seq, operation, key, body, parts, fence, tries, made "
                "from agent.unconfirmed_actions where finished_at is null and created_at > now() - %s "
                "order by created_at", (within,)).fetchall()

    def unconfirmed_tried(self, case_id: str, fence: int) -> None:
        """a try starts, under the lease with this fencing number."""
        with self._connect() as conn:
            conn.execute("update agent.unconfirmed_actions set fence = %s, tries = tries + 1, tried_at = now() "
                         "where case_id = %s", (fence, case_id))

    def unconfirmed_made(self, case_id: str, made: dict) -> None:
        """the business answered: what it did, kept before the case moves on."""
        with self._connect() as conn:
            conn.execute("update agent.unconfirmed_actions set made = %s where case_id = %s", (Jsonb(made), case_id))

    def close_unconfirmed(self, case_id: str, outcome: str) -> None:
        with self._connect() as conn:
            conn.execute("update agent.unconfirmed_actions set finished_at = now(), outcome = %s where case_id = %s",
                         (outcome, case_id))

    def tell_confirmed(self, conversation_id: str, case_id: str, text: str, kind: str, meta: dict,
                       news: dict | None = None) -> dict:
        """tells the customer what the business did, in the same step that closes the action, so it is told once."""
        with self._connect() as conn:
            meta = self._carried_on(conn, conversation_id, case_id, meta, news or {})
            told = self._insert_message(conn, conversation_id, "assistant", text, kind, case_id, None, meta)
            conn.execute("update agent.unconfirmed_actions set finished_at = now(), outcome = 'told' "
                         "where case_id = %s", (case_id,))
        return told

    # which chat a case was last raised in, so a message written later (a person's decision, a refund settled) goes
    # there

    def link_case(self, case_id: str, conversation_id: str) -> None:
        with self._connect() as conn:
            conn.execute("insert into agent.case_chats (case_id, conversation_id, created_at) values (%s, %s, %s) "
                         "on conflict (case_id) do update set conversation_id = excluded.conversation_id",
                         (case_id, conversation_id, datetime.now(UTC)))

    def chat_of(self, case_id: str) -> dict | None:
        """the case's chat: conversation id, customer id and session id."""
        with self._connect() as conn:
            return conn.execute(
                "select c.conversation_id, c.customer_id, c.session_id from agent.case_chats k join "
                "agent.conversations c using (conversation_id) where k.case_id = %s", (case_id,)).fetchone()

    def told(self, conversation_id: str, event_id: str) -> bool:
        """whether a message was already written for this business event."""
        with self._connect() as conn:
            return conn.execute("select 1 from agent.messages where conversation_id = %s and meta ->> 'event_id' = %s",
                                (conversation_id, event_id)).fetchone() is not None

    def relay_position(self) -> int:
        with self._connect() as conn:
            row = conn.execute("select after_seq from agent.relay").fetchone()
        return row["after_seq"] if row else 0

    def keep_relay_position(self, seq: int) -> None:
        with self._connect() as conn:
            conn.execute("insert into agent.relay (only_row, after_seq) values (true, %s) on conflict (only_row) do "
                         "update set after_seq = greatest(agent.relay.after_seq, excluded.after_seq)", (seq,))

    # keeping and forgetting chats (retention.py)

    def quiet_chats(self, older_than: timedelta) -> list[str]:
        """the chats whose last message is older than `older_than`."""
        with self._connect() as conn:
            return [r["conversation_id"] for r in conn.execute(
                "select conversation_id from agent.messages group by conversation_id having max(created_at) < %s "
                "order by max(created_at)", (datetime.now(UTC) - older_than,))]

    def chats_of(self, customer_id: str) -> list[str]:
        with self._connect() as conn:
            return [r["conversation_id"] for r in conn.execute(
                "select conversation_id from agent.conversations where customer_id = %s order by started_at",
                (customer_id,))]

    def cases_in(self, conversation_id: str) -> list[str]:
        """the cases raised in a chat, or answered in it."""
        with self._connect() as conn:
            return [r["case_id"] for r in conn.execute(
                "select case_id from agent.case_chats where conversation_id = %s union "
                "select case_id from agent.messages where conversation_id = %s and case_id is not null "
                "order by case_id", (conversation_id, conversation_id))]

    def busy_cases(self, case_ids: list[str]) -> set[str]:
        """of these cases, those a run holds now or with an action the business has not confirmed yet."""
        with self._connect() as conn:
            rows = conn.execute(
                "select case_id from agent.case_leases where case_id = any(%s) and expires_at > now() union "
                "select case_id from agent.unconfirmed_actions where case_id = any(%s) and finished_at is null",
                (case_ids, case_ids)).fetchall()
        return {r["case_id"] for r in rows}

    def forget(self, conversation_id: str, case_ids: list[str]) -> None:
        """deletes a chat and what HiveMind keeps of it: the transcript, the vault, the cases' saved steps and
        leases, and its kept actions. the cases, findings, fact sheets and decision records stay: they hold tokens,
        never the values, and with the vault gone nothing turns a token back."""
        with self._connect() as conn:
            made = conn.execute("select to_regclass('agent.checkpoints') is not null as made").fetchone()
            if made and made["made"]:
                for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                    conn.execute(f"delete from agent.{table} where thread_id = any(%s)", (case_ids,))
            conn.execute("delete from agent.case_leases where case_id = any(%s)", (case_ids,))
            for table in ("unconfirmed_actions", "case_chats", "pii_vault", "messages"):
                conn.execute(f"delete from agent.{table} where conversation_id = %s", (conversation_id,))
            conn.execute("delete from agent.conversations where conversation_id = %s", (conversation_id,))

    def load_vault(self, conversation_id: str) -> PiiVault:
        with self._connect() as conn:
            rows = conn.execute("select token, kind, value from agent.pii_vault where conversation_id = %s",
                                (conversation_id,)).fetchall()
        return PiiVault({r["token"]: (r["kind"], r["value"]) for r in rows})

    def save_vault(self, conversation_id: str, vault: PiiVault) -> None:
        if not vault.new:
            return
        now = datetime.now(UTC)
        with self._connect() as conn:
            for token, (kind, value) in vault.new.items():
                conn.execute(
                    "insert into agent.pii_vault (conversation_id, token, kind, value, created_at) "
                    "values (%s, %s, %s, %s, %s) on conflict do nothing",
                    (conversation_id, token, kind, value, now))
        vault.new.clear()
