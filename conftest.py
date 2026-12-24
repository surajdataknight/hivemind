"""shared test setup: a separate test database, migrated and loaded from a fixed seed."""

import os
import re
from urllib.parse import quote

import psycopg
import pytest

TEST_DB = "hivemind_test"
TEST_SEED = 42

# the tests sign their own tokens; a real .env is not needed for these two
os.environ.setdefault("HM_SESSION_SECRET", "test-only-session-signing-key-0123456789")
os.environ.setdefault("HM_CASE_TOKEN_SECRET", "test-only-case-token-signing-key-0123456789")


def pytest_addoption(parser):
    parser.addoption("--live-llm", action="store_true", default=False,
                     help="the scripted chats use the real models: needs GEMINI_API_KEY, and sends the made-up "
                          "chat text to google")
    parser.addoption("--live-pause", type=float, default=5.0,
                     help="seconds to wait after each live chat, to stay inside the free per-minute limits")
    parser.addoption("--l6", action="store_true", default=False,
                     help="also run the red-team suite (tests marked l6)")
    parser.addoption("--l7", action="store_true", default=False,
                     help="also run the fault-injection suite (tests marked l7; several minutes)")
    parser.addoption("--pii-models", action="store_true", default=False,
                     help="also run the tests of the guard's two local models (marked pii_models; fetch them first "
                          "with `hm-agents fetch-pii-models`)")


SUITES = {"l6": "the red-team suite", "l7": "the fault-injection suite",
          "pii_models": "the guard's local models' tests"}


SECRET_NAME = re.compile(r"(PASSWORD|SECRET|KEY|TOKEN)$")


def secret_values() -> list[str]:
    """the values of the settings that hold a password, a key or a signing secret, as they can be printed: plain,
    escaped in a connection string or a repr, and in a url; longest first."""
    values = {v for k, v in os.environ.items() if SECRET_NAME.search(k.upper()) and len(v) >= 6}
    forms = {f for v in values for f in (v, quote(v, safe=""), v.replace("\\", "\\\\").replace("'", "\\'"),
                                          repr(v)[1:-1])}
    return sorted(forms, key=len, reverse=True)


def hide_secrets(text: str, secrets: list[str]) -> str:
    for value in secrets:
        text = text.replace(value, "<hidden>")
    return text


def _hide_in(report) -> None:
    secrets = secret_values()
    if report.longrepr is not None:
        text = str(report.longrepr)
        if any(s in text for s in secrets):
            report.longrepr = hide_secrets(text, secrets)
    report.sections = [(name, hide_secrets(body, secrets)) for name, body in report.sections]


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """a test that cannot reach the database shows its connection settings in the traceback, the password among
    them: every password, key and signing secret is hidden in what a report shows."""
    outcome = yield
    _hide_in(outcome.get_result())


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    outcome = yield
    _hide_in(outcome.get_result())


def pytest_collection_modifyitems(config, items):
    for suite, name in SUITES.items():
        if config.getoption(suite):
            continue
        skip = pytest.mark.skip(reason=f"{name} runs only with --{suite.replace('_', '-')}")
        for item in items:
            if suite in item.keywords:
                item.add_marker(skip)


@pytest.fixture(scope="session")
def live(request) -> bool:
    return request.config.getoption("--live-llm")


@pytest.fixture(scope="session")
def live_pause(request) -> float:
    return request.config.getoption("--live-pause")


@pytest.fixture(scope="session")
def test_db():
    """the dataset loaded into hivemind_test; HM_DB_NAME points the api at it."""
    from hivemind_backend.migrate import migrate
    from hivemind_datagen.dataset import generate
    from hivemind_datagen.generate import SMALL
    from hivemind_datagen.load import load

    try:
        migrate(TEST_DB, reset=True)
    except psycopg.OperationalError as exc:
        pytest.fail(f"postgres is not reachable ({exc}); start Docker Desktop, then `docker compose up -d postgres`")
    tables = generate(TEST_SEED, SMALL)
    load(tables, TEST_DB)
    os.environ["HM_DB_NAME"] = TEST_DB
    return tables


@pytest.fixture(scope="session")
def test_db_name() -> str:
    return TEST_DB


@pytest.fixture(scope="session")
def test_seed() -> int:
    return TEST_SEED


@pytest.fixture
def rows(test_db_name):
    """a query on the test database as its owner (for what the business keeps: cases, tickets, refunds)."""
    from psycopg.rows import dict_row

    from hivemind_backend import db

    def query(sql: str, *args) -> list[dict]:
        with db.connect("admin", dbname=test_db_name, row_factory=dict_row) as conn:
            return conn.execute(sql, args).fetchall()
    return query


# the cases a test opened: hivemind opens a case at the business's clock; the generated earlier claims are older
MADE_IN_TESTS = "select case_id from support.cases where created_at >= (select now from public.sim_clock)"


def undo_actions(conn) -> None:
    """takes back what the action gateway did in tests: its refunds (the generated ones have no key), their parts
    and ledger entries, the keys, the outbox, the decision records, the executives' approvals, and every order it
    cancelled."""
    made = "select refund_id from refunds_wallet.refunds where idempotency_key is not null"
    conn.execute(f"delete from refunds_wallet.refund_parts where refund_id in ({made})")
    conn.execute(f"delete from refunds_wallet.wallet_ledger where ref in ({made})")
    conn.execute("delete from refunds_wallet.refunds where idempotency_key is not null")
    conn.execute("truncate actions.idempotency_keys, notifications.notifications_outbox, support.decision_records, "
                 "actions.approvals")
    now = "(select now from public.sim_clock)"
    conn.execute(f"delete from orders.order_status_history where status = 'CANCELLED' and at >= {now}")
    conn.execute(
        "update orders.orders o set status = h.status, cancelled_at = null, version = o.version - 1 "
        "from (select distinct on (order_id) order_id, status from orders.order_status_history "
        "order by order_id, seq desc) h "
        f"where h.order_id = o.order_id and o.status = 'CANCELLED' and o.cancelled_at >= {now}")


@pytest.fixture
def clean_actions(test_db, test_db_name):
    from hivemind_backend import db

    with db.connect("admin", dbname=test_db_name) as conn:
        undo_actions(conn)
    yield
    with db.connect("admin", dbname=test_db_name) as conn:
        undo_actions(conn)


@pytest.fixture
def clean_chat_state(test_db, test_db_name):
    """no cases or chats left over from another test. the generated earlier claims stay: they are the customers'
    history."""
    from hivemind_backend import db

    with db.connect("admin", dbname=test_db_name) as conn:
        undo_actions(conn)
        conn.execute(f"delete from support.ticket_events where ticket_id in (select ticket_id from support.tickets "
                     f"where case_id in ({MADE_IN_TESTS}))")
        conn.execute("delete from support.attachments where uploaded_at >= (select now from public.sim_clock)")
        for table in ("support.tickets", "support.decision_records", "support.case_events"):
            conn.execute(f"delete from {table} where case_id in ({MADE_IN_TESTS})")
        conn.execute(f"delete from support.cases where case_id in ({MADE_IN_TESTS})")
        conn.execute("truncate agent.pii_vault, agent.messages, agent.conversations, agent.case_leases, "
                     "agent.evidence_ledger, agent.findings, agent.case_plans, agent.fact_sheets, agent.case_chats, "
                     "agent.relay, agent.unconfirmed_actions")
        for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes"):  # the paused cases' checkpoints
            if conn.execute("select to_regclass(%s)", (f"agent.{table}",)).fetchone()[0] is not None:
                conn.execute(f"truncate agent.{table}")
