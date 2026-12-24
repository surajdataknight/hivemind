"""the input guard's local models: what they find is hidden together with what the patterns find. the models
themselves run only with --pii-models (fetched first with `hm-agents fetch-pii-models`); every other test here gives
the guard made-up finds."""

import re
import time

import pytest

from hivemind_agents import cli, settings
from hivemind_agents.backend_client import BackendError
from hivemind_agents.capabilities import input_guard, pii_finder
from hivemind_agents.capabilities.input_guard import PiiVault, guard, order_words
from hivemind_agents.capabilities.pii_finder import Find, joined, tidy
from scripted import draft, issue


def finds_of(*marked: tuple[str, str]):
    """a finder that marks the given words, wherever the guard's text holds them: (kind, words)"""
    def finder(text):
        return [Find(m.start(), m.end(), kind) for kind, words in marked for m in re.finditer(re.escape(words), text)]
    return finder


# what the models mark, made tidy


def test_tidy_keeps_sure_finds_of_the_wanted_labels_trimmed():
    text = "pls check ORD-100324 asap. Kalpit Date, Flat 9."
    raw = [(27, 40, "first_name", 0.99), (0, 3, "first_name", 0.5), (10, 20, "last_name", 0.99),
           (40, 47, "street_address", 0.97), (0, 4, "email", 0.99), (46, 47, "street_address", 0.99)]
    assert tidy(text, raw, pii_finder.NAMES.labels) == [Find(27, 38, "NAME"), Find(40, 46, "ADDRESS")]
    assert text[27:38] == "Kalpit Date" and text[40:46] == "Flat 9"


def test_tidy_drops_codes_and_finds_with_no_letter():
    text = "SAVE10 and 4521 for Rudra"
    raw = [(0, 6, "first_name", 0.99), (11, 15, "street_address", 0.99), (20, 25, "first_name", 0.99)]
    assert tidy(text, raw, pii_finder.NAMES.labels) == [Find(20, 25, "NAME")]


def test_a_first_and_a_last_name_become_one_name_and_two_people_stay_two():
    text = "Rudra Kanda and Sita, Ram"
    finds = [Find(0, 5, "NAME"), Find(6, 11, "NAME"), Find(16, 20, "NAME"), Find(22, 25, "NAME")]
    assert joined(text, finds) == [Find(0, 11, "NAME"), Find(16, 20, "NAME"), Find(22, 25, "NAME")]


def test_pieces_of_an_address_and_overlapping_finds_become_one():
    text = "now at 84, Rastogi, Silchar ok"
    finds = [Find(7, 18, "ADDRESS"), Find(20, 27, "ADDRESS"), Find(11, 18, "NAME")]
    assert joined(text, finds) == [Find(7, 27, "ADDRESS")]


# the guard with the finds


def test_a_name_the_patterns_miss_is_hidden():
    text = "pls check ORD-100324 asap\nKalpit Date"
    assert guard(text, PiiVault()).sanitised_text == text  # the patterns alone miss it
    vault = PiiVault()
    result = guard(text, vault, finder=finds_of(("NAME", "Kalpit Date")))
    assert result.sanitised_text == "pls check ORD-100324 asap\n<NAME_1>"
    assert result.pii_found == {"NAME": 1}
    assert vault.restore(result.sanitised_text) == text


def test_what_the_patterns_and_the_models_find_is_hidden_together():
    text = "Kalpit Date, 9876543210, deliver to Flat 4B, Lotus Residency"
    finder = finds_of(("NAME", "Kalpit Date, 9876543210"), ("ADDRESS", "Lotus Residency"))
    vault = PiiVault()
    result = guard(text, vault, finder=finder)
    # the phone and the address are the patterns' tokens; only the part of the find no token hides is added
    assert result.sanitised_text == "<NAME_1>, <PHONE_1>, deliver to <ADDRESS_1>"
    assert vault.entries["<NAME_1>"] == ("NAME", "Kalpit Date")
    assert vault.entries["<ADDRESS_1>"] == ("ADDRESS", "Flat 4B, Lotus Residency")
    assert vault.restore(result.sanitised_text) == text


def test_the_same_person_keeps_one_token_across_messages():
    vault = PiiVault()
    finder = finds_of(("NAME", "Rudra Kanda"))
    first = guard("Rudra Kanda ordered it", vault, finder=finder).sanitised_text
    second = guard("it was for Rudra Kanda", vault, finder=finder).sanitised_text
    assert first == "<NAME_1> ordered it" and second == "it was for <NAME_1>"


def test_a_find_made_only_of_the_customers_order_words_stays():
    asked = []

    def keep():
        asked.append(1)
        return {"sunrise", "farms", "paneer", "freedel"}

    finder = finds_of(("NAME", "Sunrise Farms"), ("NAME", "FREEDEL"), ("NAME", "Paneer Kanda"))
    result = guard("Sunrise Farms paneer was sour, FREEDEL failed, Paneer Kanda", PiiVault(), finder=finder,
                   keep=keep)
    assert result.sanitised_text == "Sunrise Farms paneer was sour, FREEDEL failed, <NAME_1>"
    assert asked == [1]  # asked once


def test_the_order_words_are_not_asked_for_when_nothing_is_left_to_hide():
    asked = []
    keep = lambda: asked.append(1) or set()  # noqa: E731
    guard("where is my order", PiiVault(), finder=finds_of(), keep=keep)
    guard("call me on 9876543210", PiiVault(), finder=finds_of(("NAME", "9876543210")), keep=keep)
    assert asked == []


def test_with_no_order_words_every_find_is_hidden():
    result = guard("Sunrise Farms was sour", PiiVault(), finder=finds_of(("NAME", "Sunrise Farms")))
    assert result.sanitised_text == "<NAME_1> was sour"


def test_finds_the_guard_cannot_place_are_still_hidden_wherever_written(monkeypatch):
    monkeypatch.setattr(input_guard, "_pieces", lambda original, text, vault: None)
    result = guard("Kalpit Date, 9876543210", PiiVault(), finder=finds_of(("NAME", "Kalpit Date")))
    assert result.sanitised_text == "<NAME_1>, <PHONE_1>"


def test_the_patterns_text_always_gives_back_the_original():
    known = [("NAME", "Priya Sharma"), ("NAME", "Priya"), ("ADDRESS", "Flat 4B, Lotus Residency")]
    texts = ["Priya Sharma here, deliver to #192, 15th Cross, 9th Main. call 9876543210 or priya@okaxis",
             "my wife Asha Menon, Flat 4B, Lotus Residency, pin 560038. card 4111 1111 1111 1111",
             "aadhaar 2345 6789 0124, dob 12/04/1990, a/c 123456789012, IFSC HDFC0001234 <b>hi</b>",
             "refund to 98765 43210 @ybl or priya sharma @ ok axis, not anu92 @ paytm",
             "regards, ravi kumar\nwe are at 84, Rastogi Lane, Silchar-944234 near the temple"]
    for text in texts:
        vault = PiiVault()
        done = guard(text, vault, known)
        original = input_guard.neutralise_markup(text)
        assert input_guard._pieces(original.strip(), done.sanitised_text, vault) is not None, text


# the order words, from the business


class Shop:
    def __init__(self, fail_list=False, fail_order=None):
        self.fail_list, self.fail_order = fail_list, fail_order

    def my_orders(self, limit):
        if self.fail_list:
            raise BackendError("listMyOrders: http 503")
        return {"orders": [{"order_id": "ORD-1"}, {"order_id": "ORD-2"}]}

    def order(self, order_id):
        if order_id == self.fail_order:
            raise BackendError("getOrder: http 503")
        lines = {"ORD-1": ["Sunrise Farms Paneer 200 g"], "ORD-2": ["Lal Qila Basmati Rice 1 kg"]}[order_id]
        return {"lines": [{"name": n} for n in lines], "coupon_code": "FREEDEL" if order_id == "ORD-1" else None}


def test_order_words_are_the_recent_items_and_codes():
    assert order_words(Shop()) == {"sunrise", "farms", "paneer", "freedel", "lal", "qila", "basmati", "rice", "kg"}


def test_the_first_call_the_business_does_not_answer_ends_the_asking():
    assert order_words(Shop(fail_order="ORD-2")) == {"sunrise", "farms", "paneer", "freedel"}
    assert order_words(Shop(fail_order="ORD-1")) == set()
    assert order_words(Shop(fail_list=True)) == set()


# in the chat service


def test_the_chat_hides_what_the_models_find_before_any_model_sees_it(service, chat_as, data, model):
    attempt = data.sole_attempt("cart below minimum", code="SAVE10")
    item = next(line["name"] for line in data.t["orders.order_lines"] if line["order_id"] == attempt["order_id"])
    item_word = re.findall(r"[A-Za-z]{3,}", item)[0]
    service.deps.finder = finds_of(("NAME", "Kalpit Date"), ("NAME", item_word))
    chat = chat_as(attempt["customer_id"])
    model.intakes.append(draft(issues=[issue("offers_coupons", coupon_code="SAVE10")]))
    chat.say(f"SAVE10 did not apply on my {item_word} order. pls check asap\nKalpit Date")
    assert model.calls and any("<NAME_1>" in call["prompt"] for call in model.calls)
    for call in model.calls:
        assert "Kalpit" not in call["prompt"]
    customer = [m for m in chat.stored() if m["role"] == "customer"][-1]
    assert customer["text"] == f"SAVE10 did not apply on my {item_word} order. pls check asap\n<NAME_1>"
    assert customer["meta"]["pii_found"] == {"NAME": 1}  # an item of the customer's own order stays


# switching them on


def test_the_models_are_on_unless_switched_off(monkeypatch):
    monkeypatch.delenv("HM_PII_MODELS", raising=False)
    assert settings.pii_models() is True
    monkeypatch.setenv("HM_PII_MODELS", "OFF")
    assert settings.pii_models() is False
    assert cli.load_pii_finder() is None
    monkeypatch.setenv("HM_PII_MODELS", "maybe")
    with pytest.raises(RuntimeError, match="on or off"):
        settings.pii_models()


def test_the_service_will_not_start_without_the_models_it_needs(monkeypatch):
    def missing():
        raise pii_finder.MissingModels("not in the cache")

    monkeypatch.setenv("HM_PII_MODELS", "on")
    monkeypatch.setattr(pii_finder, "load", missing)
    with pytest.raises(SystemExit, match="fetch-pii-models"):
        cli.load_pii_finder()


# the real models (--pii-models)


@pytest.fixture(scope="module")
def real_finder():
    try:
        return pii_finder.load()
    except pii_finder.MissingModels:
        pytest.fail("the guard's local models are not fetched: run `uv run hm-agents fetch-pii-models`")


@pytest.mark.pii_models
def test_the_first_read_after_loading_is_as_quick_as_the_rest(real_finder):
    # first among the real-model tests, so this is the first read since the fixture loaded them; a cold read took
    # 2.8 to 6 s on the laptop's cpu and a warm one about 0.4 s
    start = time.perf_counter()
    real_finder("the bread in ORD-100221 was stale")
    assert time.perf_counter() - start < 2.0


@pytest.mark.pii_models
@pytest.mark.parametrize("text, hidden", [
    ("mera naam priya venkataraman hai, ORD-100389 me rice nahi aaya", ["priya", "venkataraman"]),
    ("the watchman Bablu Oraon took the bag, ORD-100215", ["Bablu", "Oraon"]),
    ("pls refund ORD-100140\n\nthanks\nGurpreet Kaur Sandhu", ["Gurpreet", "Sandhu"]),
    ("Dilip ji ko de dena, he is at the gate", ["Dilip"]),
    ("we moved. new place is 3rd floor Kaveri Nilaya 12th cross Malleshwaram", ["Kaveri Nilaya", "12th cross"]),
])
def test_the_real_models_find_names_and_addresses_the_patterns_miss(real_finder, text, hidden):
    result = guard(text, PiiVault(), finder=real_finder).sanitised_text
    for words in hidden:
        assert words not in result, result
    assert "ORD-" not in text or re.search(r"ORD-\d+", result)


@pytest.mark.pii_models
@pytest.mark.parametrize("text", [
    "where is my order ORD-100311? it says out for delivery",
    "the Amul butter was missing and the bread was stale",
    "rider said he will come in 10 minutes but never came",
    "Diwali order was late, please refund the delivery fee",
])
def test_the_real_models_leave_ordinary_messages_alone(real_finder, text):
    assert guard(text, PiiVault(), finder=real_finder).sanitised_text == text
