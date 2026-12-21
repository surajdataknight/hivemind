"""the live map: what each customer message made hivemind do, read from the run's own trace, in memory only.

the steps must be the parts that really ran, in order, with the reason the case keeps; watching a chat must change
nothing about it; and only the panel key opens the map, since it shows the risk check."""

import pytest
from fastapi.testclient import TestClient

from hivemind_agents import live_steps, live_words, settings, tracing
from hivemind_agents.api import create_app
from hivemind_agents.capabilities import investigators
from hivemind_agents.live_map import KEEP_NS, LiveMap
from hivemind_agents.live_steps import PartRun, RunSeen
from hivemind_agents.panel import PanelReader
from hivemind_agents.relay import Relay
from hivemind_backend import auth
from scripted import NO_EXTRA_CHECKS, careful_sheet, draft, faithful_reply, issue

KEY = "k" * 40
CHECKS = [["order", "store", "delivery", "history"], ["risk"]]


@pytest.fixture
def watched(tracer):
    """a map on the tests' own tracer, beside the exporter."""
    seen = LiveMap()
    tracer.provider.add_span_processor(seen)
    yield seen
    seen._begin = seen._finish = lambda span: None  # a provider keeps its processors: this one stops watching


@pytest.fixture
def api(service, watched):
    return TestClient(create_app(service, PanelReader(settings.agent_conninfo()), KEY, live=watched))


def as_panel(key=KEY) -> dict:
    return {"Authorization": f"Bearer {key}"}


def missing_item(chat_as, data, model, part="store_miss", fault_type="missing_item"):
    fault = data.fault(fault_type, part)
    sku = fault["claim"]["skus"][0]
    line = next(x for x in data.t["orders.order_lines"] if x["order_id"] == fault["order_id"] and x["sku"] == sku)
    words = line["name"].split("(")[0].strip()
    model.intakes.append(draft(issues=[issue("item_missing_or_wrong", order_id=fault["order_id"], items=[words])]))
    model.intakes.append(NO_EXTRA_CHECKS)
    model.reconciles.append(careful_sheet)
    chat = chat_as(fault["customer_id"])
    done = chat.say(f"The {words} never came in {fault['order_id']}.", client_msg_id="m-1")
    return chat, done


def at(story: dict) -> list[list[str]]:
    return [step["at"] for step in story["steps"]]


def decide(backend_http, rows, case_id: str, body: dict) -> None:
    (ticket,) = rows("select ticket_id from support.tickets where case_id = %s", case_id)
    made = backend_http.post(f"/v1/console/tickets/{ticket['ticket_id']}/decision", json=body,
                             headers={"Authorization": f"Bearer {auth.issue_console_token('EXEC-02')[0]}"})
    assert made.status_code == 200, made.text


# whole chats


@pytest.mark.db
def test_a_refund_shows_every_part_that_ran_in_order(chat_as, data, model, watched):
    chat, done = missing_item(chat_as, data, model)
    (story,) = watched.stories(chat.conversation_id)
    assert at(story) == [["identity"], ["guard"], ["guard", "intake"], ["manager"], ["lead"], ["validator"],
                         ["scheduler"], *CHECKS, ["reconciler"], ["rules"], ["router"], ["planner"], ["gateway"],
                         ["comm"]]
    assert (story["message_id"], story["running"], story["waits"]) == ("m-1", False, None)
    assert {s["state"] for s in story["steps"]} == {"done"} and all(s["title"] and s["why"] for s in story["steps"])
    assert [s["at"] for s in story["steps"] if s["answers"]] == [["comm"]] and story["steps"][-1]["answers"]
    assert [s["at"] for s in story["steps"] if s["pays"]] == [["gateway"]]
    assert done["message"]["case_id"] in [s["saved"] for s in story["steps"]]
    # an ai cell lights only where a model was asked, and every call is counted
    assert {cell for s in story["steps"] for cell in s["ai"]} == {"guard", "intake", "lead", "reconciler", "comm"}
    assert story["asked"] == len(model.calls) + len(model.checked)


@pytest.mark.db
def test_a_plain_question_shows_the_short_path_and_no_ai(chat_as, data, model, watched):
    order = data.live_order("OUT_FOR_DELIVERY")
    chat = chat_as(order["customer_id"])
    chat.say(f"Where is my order {order['order_id']}?")
    (story,) = watched.stories(chat.conversation_id)
    assert at(story) == [["identity"], ["guard"], ["intake"], ["manager"], ["order", "delivery"], ["comm"]]
    assert story["asked"] == 0 and not any(s["ai"] for s in story["steps"])


@pytest.mark.db
def test_the_steps_grow_while_the_message_is_worked_and_are_only_added_at_the_end(chat_as, data, model, watched):
    during = {}

    def writes(prompt: str) -> str:  # the map as someone watching sees it while the reply is being written
        (run,) = watched._runs.values()
        (during["story"],) = watched.stories(run.get("session.id"))
        return faithful_reply(prompt)

    model.replies.append(writes)
    chat, _ = missing_item(chat_as, data, model)
    (after,) = watched.stories(chat.conversation_id)
    before = during["story"]
    assert before["running"] and before["took_ms"] is None and after["took_ms"] >= 0
    assert before["steps"][-1]["at"] == ["comm"] and before["steps"][-1]["state"] == "running"
    assert not any(s["answers"] for s in before["steps"])  # the reply is not known yet
    assert [s["id"] for s in before["steps"]] == [s["id"] for s in after["steps"]][:len(before["steps"])]


@pytest.mark.db
def test_a_persons_decision_goes_on_in_the_same_story(chat_as, data, model, rows, service, backend_http, watched):
    chat, done = missing_item(chat_as, data, model, "false_claim", "fraud_ring")
    (waiting,) = watched.stories(chat.conversation_id)
    assert (waiting["waits"], waiting["running"]) == ("person", False)
    assert at(waiting)[-3:] == [["ticket"], ["comm"], []] and waiting["steps"][-1]["person"]
    assert waiting["steps"][-1]["state"] == "running" and waiting["steps"][-2]["answers"]

    decide(backend_http, rows, done["message"]["case_id"], {"decision": "reject", "reason": "records_show_it_arrived"})
    Relay(service.deps.tickets).poll_once()
    (story,) = watched.stories(chat.conversation_id)
    assert (story["waits"], story["message_id"]) == (None, "m-1")
    assert at(story) == at(waiting) + [["ticket"], ["comm"]]
    assert [s["id"] for s in story["steps"]][:len(waiting["steps"])] == [s["id"] for s in waiting["steps"]]
    assert story["steps"][-2]["title"] == "They said no" and story["steps"][-1]["answers"]
    assert {s["state"] for s in story["steps"]} == {"done"}
    assert story["took_ms"] == waiting["took_ms"]  # how long the customer waited for the first answer


@pytest.mark.db
def test_an_approved_payment_passes_the_one_part_that_moves_money(chat_as, data, model, rows, service, backend_http,
                                                                  watched):
    chat, done = missing_item(chat_as, data, model, "false_claim", "fraud_ring")
    case_id = done["message"]["case_id"]
    (ticket,) = rows("select handoff from support.tickets where case_id = %s", case_id)
    part = ticket["handoff"]["claims"][0]["part"]
    line = next(x for x in data.t["orders.order_lines"] if x["order_id"] == ticket["handoff"]["order_id"]
                and f"line:{x['line_no']}" == part)
    decide(backend_http, rows, case_id, {"decision": "approve", "way": "wallet_credit", "parts": [
        {"part": part, "amount_paise": line["qty"] * line["unit_paise"]}]})
    Relay(service.deps.tickets).poll_once()
    (story,) = watched.stories(chat.conversation_id)
    assert at(story)[-3:] == [["ticket"], ["gateway"], ["comm"]] and story["steps"][-2]["pays"]


@pytest.mark.db
def test_each_message_is_its_own_story_in_the_order_sent(chat_as, data, model, watched):
    chat, _ = missing_item(chat_as, data, model)
    chat.say("Thank you", client_msg_id="m-2")
    stories = watched.stories(chat.conversation_id)
    assert [s["message_id"] for s in stories] == ["m-1", "m-2"]
    assert at(stories[1]) == [["identity"], ["guard"], ["intake"], ["comm"]]
    assert watched.stories("CONV-ANOTHER") == []


@pytest.mark.db
def test_a_fault_in_the_map_never_reaches_the_chat(chat_as, data, model, watched, monkeypatch):
    def broken(*_):
        raise RuntimeError("the map is broken")

    monkeypatch.setattr(watched, "_begin", broken)
    monkeypatch.setattr(watched, "_finish", broken)
    chat, done = missing_item(chat_as, data, model)
    assert done["message"]["kind"] == "refunded" and watched.stories(chat.conversation_id) == []


# who may see it


@pytest.mark.db
def test_the_map_needs_the_panel_key_and_a_customers_session_is_not_one(api, chat_as, data, model):
    chat, _ = missing_item(chat_as, data, model)
    where = f"/v1/panel/live/{chat.conversation_id}"
    assert api.get(where).status_code == 401
    assert api.get(where, headers=as_panel("x" * 40)).status_code == 401
    assert api.get(where, headers={"Authorization": f"Bearer {chat.token}"}).status_code == 401
    (story,) = api.get(where, headers=as_panel()).json()["stories"]
    assert story["message_id"] == "m-1" and ["risk"] in at(story)


@pytest.mark.db
def test_with_no_key_set_or_no_map_the_address_is_off(service, watched):
    reader = PanelReader(settings.agent_conninfo())
    for app in (create_app(service, reader, None, live=watched), create_app(service, reader, KEY)):
        response = TestClient(app).get("/v1/panel/live/CONV-1", headers=as_panel())
        assert response.status_code == 503 and "HM_PANEL_KEY" in response.json()["detail"]


@pytest.mark.db
def test_an_erased_chat_is_gone_from_the_map(api, chat_as, data, model, service, watched):
    order = data.live_order("OUT_FOR_DELIVERY")
    chat = chat_as(order["customer_id"])
    chat.say(f"Where is my order {order['order_id']}?")
    assert len(watched.stories(chat.conversation_id)) == 1
    service.deps.store.forget(chat.conversation_id, [])
    assert api.get(f"/v1/panel/live/{chat.conversation_id}", headers=as_panel()).status_code == 404
    assert watched.stories(chat.conversation_id) == []


# what is kept


def runs_of(seen: LiveMap, *chats: str) -> None:
    tracer = tracing.Tracer(tracing.make_provider(None))
    tracer.provider.add_span_processor(seen)
    for chat in chats:
        with tracer.run(chat, "CUST-1", "") as span:
            span.set_attribute("hivemind.client_msg_id", f"of {chat}")
            with tracer.capability("session_identity_verifier"):
                pass


def test_only_the_last_runs_are_kept():
    seen = LiveMap(keep=2)
    runs_of(seen, "A", "B", "C")
    assert [len(seen.stories(c)) for c in "ABC"] == [0, 1, 1]


def test_a_run_older_than_a_day_is_dropped_when_the_next_one_starts():
    seen = LiveMap()
    runs_of(seen, "A")
    next(iter(seen._runs.values())).started -= KEEP_NS + 1
    runs_of(seen, "B")
    assert [len(seen.stories(c)) for c in "AB"] == [0, 1]


def test_a_read_outside_a_message_is_not_a_run():
    seen, tracer = LiveMap(), tracing.Tracer(tracing.make_provider(None))
    tracer.provider.add_span_processor(seen)
    with tracer.tool("getAttachment"):
        pass
    assert len(seen._runs) == 0


# the words


def test_every_check_has_its_cell_its_question_and_its_name():
    assert set(live_words.CELL) == set(investigators.ALL)
    assert set(live_words.CELL.values()) == set(live_words.NAME) == set(live_words.ASKS)


def test_a_part_that_got_no_answer_says_so_and_claims_nothing():
    step = live_steps.tell([RunSeen([PartRun("policy_eligibility_engine", 1, 2, failed=True)], running=False,
                                    trouble=True, reply_kind="trouble")])[0]
    assert step[0]["state"] == "failed" and step[0]["why"] == "HiveMind stops here rather than guess."
    assert step[-1]["at"] == ["comm"] and step[-1]["answers"]


def test_a_rules_code_the_map_does_not_know_is_still_readable():
    assert live_words.rule_reason("some_new_rule;over_the_case_limit") == "it is over what HiveMind may pay on one case"
    assert live_words.rule_reason("some_new_rule") == "some new rule"


# what the chat screen is told beside the words


@pytest.mark.db
def test_a_paid_reply_carries_its_receipt_as_the_business_confirmed_it(chat_as, data, model, rows):
    chat, done = missing_item(chat_as, data, model)
    (refund,) = rows("select order_id, amount_paise, destination from refunds_wallet.refunds where case_id = %s",
                     done["message"]["case_id"])
    (paid,) = done["message"]["paid"]
    assert (paid["amount_paise"], paid["to"], paid["cancelled"]) == (refund["amount_paise"], refund["destination"],
                                                                     False)
    assert paid["order_id"] == refund["order_id"] and chat.shown()[-1]["paid"] == [paid]
    assert done["message"]["with_a_person"] is False and chat.shown()[0]["paid"] == []
    said = next(m for m in chat.shown() if m["role"] == "customer")
    assert said["client_msg_id"] == "m-1"  # what ties a message to its story on the map


@pytest.mark.db
def test_a_case_with_a_person_is_marked_until_it_is_decided(chat_as, data, model, rows, service, backend_http):
    chat, done = missing_item(chat_as, data, model, "false_claim", "fraud_ring")
    assert done["message"]["with_a_person"] is True and done["message"]["paid"] == []
    decide(backend_http, rows, done["message"]["case_id"], {"decision": "reject", "reason": "records_show_it_arrived"})
    Relay(service.deps.tickets).poll_once()
    assert chat.shown()[-1]["with_a_person"] is False
