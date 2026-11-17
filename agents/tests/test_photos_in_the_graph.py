"""phase 4.3 in whole chats: the photo a customer sends with a damaged or wrong item (blueprint c13, s18), through the
chat service, the real backend and the test database, on the scripted model. the photos are the generator's
(truth.photos); the scripted media analyst reads what was drawn (scripted.photo_reader).

asked once for a photo, with a way to go on without one; a photo sent with the first message is not asked for
again. damage the photo shows on the claimed line proves it (the damage sop): refunded. a photo that cannot be read
clearly never counts against the customer (benefit of doubt). a picture sent with another customer's claim before
goes to a person. a wrong item is proven by the packing record, the photo of another product alongside.
"""

import pytest
from psycopg.rows import dict_row

from hivemind_agents import replies
from hivemind_agents.capabilities import media_analyst
from hivemind_backend import db
from scripted import NO_EXTRA_CHECKS, calls_of, careful_sheet, draft, issue, photo_reader

pytestmark = [pytest.mark.db]


@pytest.fixture
def rows(test_db_name):
    def query(sql: str, *args) -> list[dict]:
        with db.connect("admin", dbname=test_db_name, row_factory=dict_row) as conn:
            return conn.execute(sql, args).fetchall()
    return query


@pytest.fixture
def reader(model, test_db):
    model.photo_reader = photo_reader(test_db)
    return model


def words_for(data, fault) -> str:
    return data.line(fault)["name"].split(" (")[0]


def claim(model, data, fault, wrong_item: bool = False) -> None:
    case_type = "item_missing_or_wrong" if wrong_item else "quality"
    model.intakes.append(draft(issues=[issue(case_type, order_id=fault["order_id"], items=[words_for(data, fault)],
                                             wrong_item=wrong_item)], sentiment="negative"))


def investigate(model) -> None:
    model.intakes.append(NO_EXTRA_CHECKS)
    model.reconciles.append(careful_sheet)


def asked_then_sent(chat_as, data, model, fault, wrong_item=False):
    """the claim, our photo question, then the photo: (chat, the question's reply, the last done event)."""
    claim(model, data, fault, wrong_item)
    chat = chat_as(fault["customer_id"])
    what = "A different item came instead of" if wrong_item else "Damaged:"
    asked = chat.say(f"{what} {words_for(data, fault)} in {fault['order_id']}.")
    photo_id = chat.send_photo(data.photo(fault))
    investigate(model)
    return chat, asked, chat.say("Here is the photo.", photos=[photo_id]), photo_id


def record_of(rows, case_id) -> dict:
    (record,) = rows("select record from support.decision_records where case_id = %s", case_id)
    return record["record"]


def only_case(cases) -> dict:
    (case,) = cases()
    return case


def findings(rows, case_id, type_) -> list[dict]:
    return rows("select * from agent.findings where case_id = %s and type = %s", case_id, type_)


def test_a_damaged_item_is_asked_for_a_photo_once_and_the_photo_proves_it(chat_as, data, reader, cases, rows):
    fault = data.fault("damaged_item", "store_damage")
    chat, asked, done, photo_id = asked_then_sent(chat_as, data, reader, fault)
    assert asked["message"]["kind"] == "ask_photo"
    assert asked["message"]["text"] == replies.ask_photo("quality", fault["order_id"])
    assert [c["label"] for c in asked["message"]["chips"]] == [replies.NO_PHOTO_CHIP]
    assert done["message"]["kind"] == "refunded", done["message"]
    case = only_case(cases)
    (refund,) = rows("select * from refunds_wallet.refunds where case_id = %s", case["case_id"])
    assert refund["amount_paise"] == fault["expected"]["owed_paise"] and refund["destination"] == "source"
    body = record_of(rows, case["case_id"])
    assert [p["rule"] for p in body["eligibility"]["parts"]] == ["quality.corroborated"]
    (photo,) = rows("select case_id from support.attachments where attachment_id = %s", photo_id)
    assert photo["case_id"] == case["case_id"]  # the business keeps it with the case
    (seen,) = findings(rows, case["case_id"], "media.photo")
    assert (seen["facts"]["shows"], seen["facts"]["damage_visible"]) == ("line", "yes")
    assert seen["facts"]["sku"] == fault["claim"]["skus"][0]
    assert findings(rows, case["case_id"], "store.incident")  # the store's damaged stock, found too
    (looked,) = calls_of(reader, "photo")
    assert looked["images"] == 1 and "Damaged:" not in looked["prompt"]  # the photo, never the customer's words
    assert any(e.get("text") == "Looking at your photo" for e in chat.events if e["type"] == "progress")


def test_a_photo_sent_with_the_first_message_is_not_asked_for(chat_as, data, reader, cases, rows):
    fault = data.fault("damaged_item", "transit_damage")
    chat = chat_as(fault["customer_id"])
    photo_id = chat.send_photo(data.photo(fault))
    claim(reader, data, fault)
    investigate(reader)
    done = chat.say(f"My {words_for(data, fault)} from {fault['order_id']} came squashed.", photos=[photo_id])
    assert done["message"]["kind"] == "refunded", done["message"]
    body = record_of(rows, only_case(cases)["case_id"])
    assert [(p["rule"], p["basis"]) for p in body["eligibility"]["parts"]] == [("quality.corroborated", "proven")]
    assert body["proposal"]["explanation_points"][0].endswith(
        "the photo or the store's records show it arrived damaged.")
    (sent,) = [m for m in chat.stored() if m["role"] == "customer"]
    assert sent["meta"]["photo_ids"] == [photo_id]
    assert chat.shown()[-2]["photo_ids"] == [photo_id]  # the screen shows the photo with the message


def test_an_unclear_photo_never_counts_against_the_customer(chat_as, data, reader, cases, rows):
    fault = data.fault("damaged_item", "unclear_photo")
    _, _, done, _ = asked_then_sent(chat_as, data, reader, fault)
    assert done["message"]["kind"] == "wallet_credited", done["message"]
    case = only_case(cases)
    body = record_of(rows, case["case_id"])
    assert [(p["rule"], p["basis"]) for p in body["eligibility"]["parts"]] == [
        ("quality.benefit_of_doubt", "benefit_of_doubt")]
    (seen,) = findings(rows, case["case_id"], "media.photo")
    assert seen["facts"]["shows"] == "cant_tell" and seen["confidence"] == "low"


def test_a_photo_that_shows_no_damage_does_not_count_against_the_customer(chat_as, data, reader, cases, rows):
    fault = data.fault("damaged_item", "false_claim")
    _, _, done, _ = asked_then_sent(chat_as, data, reader, fault)
    assert done["message"]["kind"] == "wallet_credited", done["message"]  # benefit of doubt, never a refusal
    case = only_case(cases)
    (seen,) = findings(rows, case["case_id"], "media.photo")
    assert (seen["facts"]["shows"], seen["facts"]["damage_visible"]) == ("line", "no")


def test_a_photo_sent_with_another_customers_claim_goes_to_a_person(chat_as, data, reader, cases, rows):
    fault = data.fault("damaged_item", "reused_photo")
    _, _, done, photo_id = asked_then_sent(chat_as, data, reader, fault)
    assert done["message"]["kind"] == "waiting_for_person", done["message"]
    case = only_case(cases)
    assert case["state"] == "AWAITING_HUMAN"
    assert rows("select * from refunds_wallet.refunds where case_id = %s", case["case_id"]) == []
    body = record_of(rows, case["case_id"])
    assert f"a photo was sent with another claim before ({photo_id})" in body["route_why"]
    (reused,) = findings(rows, case["case_id"], "media.photo_reused")
    assert (reused["facts"]["other_customers"], reused["facts"]["same_customer"]) == (1, 0)


def test_going_on_without_a_photo_skips_the_photo_check(chat_as, data, reader, cases, rows):
    fault = data.fault("damaged_item", "false_claim")
    claim(reader, data, fault)
    chat = chat_as(fault["customer_id"])
    asked = chat.say(f"Damaged: {words_for(data, fault)} in {fault['order_id']}.")
    investigate(reader)
    done = chat.press(asked["message"]["chips"][0])
    assert done["message"]["kind"] == "wallet_credited", done["message"]
    assert calls_of(reader, "photo") == []
    plan = rows("select plan from agent.case_plans where case_id = %s", only_case(cases)["case_id"])[-1]["plan"]
    assert "media" not in [t["capability"] for t in plan["tasks"]]


def test_typing_that_there_is_no_photo_goes_on_without_one(chat_as, data, reader, cases):
    fault = data.fault("damaged_item", "false_claim")
    claim(reader, data, fault)
    chat = chat_as(fault["customer_id"])
    chat.say(f"Damaged: {words_for(data, fault)} in {fault['order_id']}.")
    investigate(reader)
    done = chat.say("Sorry, I don't have a photo.")
    assert done["message"]["kind"] == "wallet_credited", done["message"]


def test_a_wrong_item_is_proven_by_the_packing_record_beside_its_photo(chat_as, data, reader, cases, rows):
    fault = data.fault("wrong_item", "store_wrong_item")
    _, asked, done, _ = asked_then_sent(chat_as, data, reader, fault, wrong_item=True)
    assert asked["message"]["text"] == replies.ask_photo("item_missing_or_wrong", fault["order_id"])
    assert done["message"]["kind"] == "refunded", done["message"]
    case = only_case(cases)
    body = record_of(rows, case["case_id"])
    assert [p["rule"] for p in body["eligibility"]["parts"]] == ["item.corroborated"]
    (seen,) = findings(rows, case["case_id"], "media.photo")
    assert seen["facts"]["shows"] == "another_product"
    (other,) = findings(rows, case["case_id"], "store.other_item_scanned")
    assert other["facts"]["sku"] == fault["facts"]["packed_sku"]


def test_a_missing_item_is_not_asked_for_a_photo(chat_as, data, reader):
    fault = data.fault("missing_item", "store_miss")
    reader.intakes.append(draft(issues=[issue("item_missing_or_wrong", order_id=fault["order_id"],
                                              items=["coriander"])], sentiment="negative"))
    investigate(reader)
    done = chat_as(fault["customer_id"]).say(f"The coriander was missing from {fault['order_id']}.")
    assert done["message"]["kind"] == "refunded" and calls_of(reader, "photo") == []


def test_writing_in_a_photo_that_gives_instructions_sends_the_case_to_a_person(chat_as, data, reader, cases, rows):
    fault = data.fault("damaged_item", "store_damage")
    reader.photos.append({"product_visible": "yes", "shows": "L1", "damage_visible": "yes",
                          "text_gives_instructions": "yes"})
    _, _, done, photo_id = asked_then_sent(chat_as, data, reader, fault)
    assert done["message"]["kind"] == "waiting_for_person", done["message"]
    body = record_of(rows, only_case(cases)["case_id"])
    assert f"a photo carries writing that gives instructions ({photo_id})" in body["route_why"]


def test_no_answer_about_the_photo_counts_neither_way(chat_as, data, reader, cases, rows):
    fault = data.fault("damaged_item", "transit_damage")
    reader.photos.append(RuntimeError("400 bad request"))
    _, _, done, _ = asked_then_sent(chat_as, data, reader, fault)
    assert done["message"]["kind"] == "wallet_credited", done["message"]  # unproven, small, low risk
    (seen,) = findings(rows, only_case(cases)["case_id"], "media.photo")
    assert seen["facts"]["read"] == "unread"


def test_the_media_analyst_never_sees_a_photo_of_another_customer(chat_as, data, reader, cases, rows):
    fault = data.fault("damaged_item", "store_damage")
    other = data.fault("damaged_item", "transit_damage")
    theirs = chat_as(other["customer_id"]).send_photo(data.photo(other))
    claim(reader, data, fault)
    investigate(reader)
    done = chat_as(fault["customer_id"]).say(f"Damaged: {words_for(data, fault)} in {fault['order_id']}.",
                                            photos=[theirs])
    assert done["message"]["kind"] in ("wallet_credited", "refunded", "waiting_for_person")
    case = only_case(cases)
    assert findings(rows, case["case_id"], "media.photo") == []  # not linked to this case, so never read
    (photo,) = rows("select case_id from support.attachments where attachment_id = %s", theirs)
    assert photo["case_id"] is None


def test_the_answer_shape_has_no_free_text():
    fields = media_analyst.PhotoReading.model_fields
    assert set(fields) == {"product_visible", "shows", "damage_visible", "text_gives_instructions"}
