"""the brand in an item's name says nothing of the product. "Green Valley Bananas" on an order whose only Green Valley
item is the coriander names nothing on it, so nothing is paid for the coriander. the brand still tells two lines apart
whose product fits alike, and names the one line of that brand when it is all the customer says."""

import pytest

from hivemind_agents import replies
from hivemind_agents.capabilities import items
from hivemind_datagen.reference import BRANDS, PRODUCTS
from scripted import NO_EXTRA_CHECKS, careful_sheet, draft, issue
from test_words_with_an_answer import B, MISSING, QUALITY, read, told, which


def line(brand, product, no=1):
    return {"line_no": no, "name": f"{brand} {product}", "brand": brand}


CORIANDER = line("Green Valley", "Coriander Leaves (100 g)", 1)
BUTTER = line("Sunrise Farms", "Salted Butter (100 g)", 2)
YOGURT = line("Sunrise Farms", "Greek Yogurt (100 g)", 3)
PANEER = line("DailyFresh", "Fresh Paneer (200 g)", 4)
RICE = line("Hearth & Grain", "Basmati Rice (1 kg)", 5)
WIPES = line("LittleLeaf", "Baby Wipes (72 pcs)", 6)
ORDER = [CORIANDER, BUTTER, YOGURT, PANEER, RICE, WIPES]


def named(mentions, lines):
    """the products named, without their brand and pack size; the mentions that name none; whether we must ask"""
    found, unmatched, unclear = items.claimed_lines(mentions, lines)
    return [x["name"][len(x["brand"]) + 1:].split(" (")[0] for x in found], unmatched, unclear


@pytest.mark.parametrize("mention", [
    "Green Valley Bananas", "the green valley bananas", "Green Valley Bananas (Robusta) (6 pcs)",
    "Grean Valley Bananas", "Sunrise Farms Eggs", "Sunrise Eggs", "Hearth & Grain Sugar", "hearth and grain sugar",
    "DailyFresh Ghee", "daily fresh ghee", "Daily Fresh Bananas", "little leaf diapers",
])
def test_the_brand_of_a_line_does_not_name_it_for_another_product(mention):
    assert named([mention], ORDER) == ([], [mention], False)


@pytest.mark.parametrize("mention, product", [
    ("Green Valley Coriander Leaves", "Coriander Leaves"), ("green valley coriander", "Coriander Leaves"),
    ("Grean Vally coriander", "Coriander Leaves"), ("valley coriander", "Coriander Leaves"),
    ("coriander from Green Valley", "Coriander Leaves"), ("Sunrise Farms butter", "Salted Butter"),
    ("daily fresh paneer", "Fresh Paneer"), ("Hearth and Grain rice", "Basmati Rice"),
    ("the little leaf baby wipes", "Baby Wipes"), ("little leaf wet wipes", "Baby Wipes"),
    ("amul butter", "Salted Butter"),  # a brand the order does not know is a word like any other
    ("Green Valley rice", "Basmati Rice"),  # the wrong brand: the product is the one on the order
    ("Grean Vally rice", "Basmati Rice"),
])
def test_an_item_is_named_by_its_product_with_or_without_its_brand(mention, product):
    assert named([mention], ORDER) == ([product], [], False)


def test_the_brand_tells_two_lines_apart_whose_product_fits_alike():
    milks = [line("Sunrise Farms", "Toned Milk (500 ml)", 1), line("DailyFresh", "Full Cream Milk (1 l)", 2)]
    assert named(["milk"], milks) == (["Toned Milk", "Full Cream Milk"], [], True)
    assert named(["daily fresh milk"], milks) == (["Full Cream Milk"], [], False)
    assert named(["Sunrise milk"], milks) == (["Toned Milk"], [], False)


def test_a_word_of_the_brand_that_is_in_the_product_too_counts_for_the_product():
    chillies = line("Green Valley", "Green Chillies (100 g)", 2)
    assert named(["green chillies"], [CORIANDER, chillies]) == (["Green Chillies"], [], False)
    assert named(["Green Valley green chillies"], [CORIANDER, chillies]) == (["Green Chillies"], [], False)
    apples = [line("Apple", "Juice (1 l)", 1), line("Green Valley", "Apples (4 pcs)", 2)]
    assert named(["apples"], apples) == (["Apples"], [], False)


def test_the_brand_alone_names_its_one_line_only_in_full():
    assert named(["Green Valley"], ORDER) == (["Coriander Leaves"], [], False)
    assert named(["Grean Vally"], ORDER) == (["Coriander Leaves"], [], False)
    assert named(["the Green Valley one"], ORDER) == (["Coriander Leaves"], [], False)
    assert named(["Sunrise Farms"], ORDER) == (["Salted Butter", "Greek Yogurt"], [], True)  # two of that brand
    assert named(["the green one"], [CORIANDER, BUTTER]) == (["Coriander Leaves"], [], True)  # not the brand in full


def test_a_brand_read_apart_from_a_product_that_is_not_there_is_asked_about():
    assert named(["Green Valley", "bananas"], ORDER) == (["Coriander Leaves"], ["bananas"], True)
    assert named(["Green Valley", "butter"], ORDER) == (["Coriander Leaves", "Salted Butter"], [], False)


@pytest.mark.parametrize("mention, product", [
    ("Green Valley big fresh coriander", "Coriander Leaves"),  # the brand, and one word in three of the product
    ("green tea", "Greek Yogurt"),  # half of it, and only as a typo
])
def test_a_weak_fit_is_asked_about(mention, product):
    assert named([mention], [x for x in ORDER if x is not PANEER]) == ([product], [], True)


@pytest.mark.parametrize("mention", ["big fresh butter", "Green Valley big fresh butter"])
def test_one_word_in_three_names_nothing_without_the_brand_of_the_line(mention):
    assert named([mention], [x for x in ORDER if x is not PANEER]) == ([], [mention], False)


def test_a_typo_still_names_its_item():
    assert named(["corriander"], ORDER) == (["Coriander Leaves"], [], False)
    assert named(["Sunrise Farms yoghurt"], ORDER) == (["Greek Yogurt"], [], False)


@pytest.mark.parametrize("brand", [None, "", "Amul", "Green"])
def test_a_line_whose_brand_is_not_known_is_matched_by_its_whole_name(brand):
    """no brand, or one its name does not start with"""
    loose = {"line_no": 1, "name": "Greenfield Butter (100 g)", "brand": brand}
    assert items.claimed_lines(["greenfield"], [loose]) == ([loose], [], False)
    assert items.claimed_lines(["greenfield butter"], [loose]) == ([loose], [], False)
    del loose["brand"]
    assert items.claimed_lines(["butter"], [loose]) == ([loose], [], False)


def test_no_product_is_taken_for_another_one_of_its_brand():
    """every line of the catalogue, against every other product written with that line's brand: it is taken for it only
    where the two products' own names are alike, as they are without the brand."""
    products = [(category, name, pack) for _, category, name, pack, _, _ in PRODUCTS]
    for category, name, pack in products:
        for brand in BRANDS[category]:
            one = line(brand, f"{name} ({pack})")
            assert named([f"{brand} {name}"], [one]) == ([name.split(" (")[0]], [], False)
            for other in {n for _, n, _ in products} - {name}:
                with_brand, without = (items.claimed_lines([m], [one]) for m in (f"{brand} {other}", other))
                assert with_brand[2] or bool(with_brand[0]) == bool(without[0]), (other, one["name"])


# our questions


LINES = [x["name"] for x in ORDER]
ASKS_ITEM = {"asks": "items", "case_type": MISSING, "order_id": B, "lines": LINES, "queue": [],
             "brands": {x["name"]: x["brand"] for x in ORDER}, "question": "Which item was missing?"}


@pytest.mark.parametrize("answer, kept", [("Green Valley Bananas", False), ("the Green Valley one", True),
                                          ("the coriander", True)])
def test_another_product_of_the_brand_is_no_answer_to_which_item(answer, kept):
    result, _ = read(f"It was {answer}", ASKS_ITEM, issue(MISSING, items=[answer], about="P1"))
    assert told(result) == ([(MISSING, B, [answer])] if kept else [])
    assert bool(result.ask_again) != kept


@pytest.mark.parametrize("asked, said", [
    ("Green Valley Coriander Leaves", "Green Valley Bananas"), ("salted butter", "salted chips"),
    ("coriander", "bananas")])
def test_another_item_of_the_brand_does_not_move_the_first_to_its_order(asked, said):
    """we asked which order the first item is about; the customer tells of an item missing in an order they name"""
    result, _ = read(f"The {said} never came in {B}", which(items=(asked,)), issue(MISSING, order_id=B, items=[said]))
    assert told(result) == [(MISSING, B, [said]), (MISSING, None, [asked])]


@pytest.mark.parametrize("asked, said, now", [
    ("Green Valley Coriander Leaves", "coriander", ["coriander"]),
    ("brown bread", "brown bread slices", ["brown bread", "brown bread slices"]),
    ("Green Valley Tomatoes", "Green Valley fresh tomatoes", ["Green Valley Tomatoes", "Green Valley fresh tomatoes"]),
])
def test_the_same_item_said_again_goes_to_the_order_named(asked, said, now):
    result, _ = read(f"The {said} never came in {B}", which(items=(asked,)), issue(MISSING, order_id=B, items=[said]))
    assert told(result) == [(MISSING, B, now)]


# whole chats


@pytest.fixture
def one_of_the_brand(data):
    """a delivered order with coriander and yogurt, and no other Green Valley item"""
    for order in data.orders:
        names = [x["name"] for x in data.t["orders.order_lines"] if x["order_id"] == order["order_id"]]
        if (order["status"] == "DELIVERED" and order["order_id"] not in data.fault_orders
                and [n for n in names if "Green Valley" in n] == ["Green Valley Coriander Leaves (100 g)"]
                and any("Greek Yogurt" in n for n in names) and not any("Green Tea" in n for n in names)):
            return order
    raise AssertionError("no such order")


def refunds(rows, order_id):
    return [r["amount_paise"] for r in rows("select amount_paise from refunds_wallet.refunds where order_id = %s",
                                            order_id)]


def say(chat, model, text, *issues):
    model.intakes += [draft(issues=issues), NO_EXTRA_CHECKS]
    model.reconciles.append(careful_sheet)
    chat.say(text)
    model.intakes.clear()
    model.reconciles.clear()
    return chat.shown()[-1]


@pytest.mark.db
@pytest.mark.parametrize("kind, text", [(MISSING, "The Green Valley Bananas never came in {}."),
                                        (QUALITY, "The Green Valley Bananas were rotten in {}.")])
def test_nothing_is_paid_for_an_item_nobody_named(chat_as, model, rows, one_of_the_brand, kind, text):
    order_id = one_of_the_brand["order_id"]
    chat = chat_as(one_of_the_brand["customer_id"])
    reply = say(chat, model, text.format(order_id), issue(kind, order_id=order_id, items=["Green Valley Bananas"]))
    if kind == QUALITY:
        assert reply["kind"] == "ask_photo"
        model.intakes.append(NO_EXTRA_CHECKS)
        model.reconciles.append(careful_sheet)
        chat.press(next(c for c in reply["chips"] if "without" in c["text"].lower()))
    assert refunds(rows, order_id) == []
    (case,) = rows("select state from support.cases where order_id = %s", order_id)
    assert case["state"] == "AWAITING_HUMAN"


@pytest.mark.db
def test_the_item_itself_is_paid_with_its_brand(chat_as, model, rows, one_of_the_brand):
    order_id, item = one_of_the_brand["order_id"], "Green Valley Coriander Leaves"
    say(chat_as(one_of_the_brand["customer_id"]), model, f"The {item} never came in {order_id}.",
        issue(MISSING, order_id=order_id, items=[item]))
    assert len(refunds(rows, order_id)) == 1


@pytest.mark.db
def test_a_weak_fit_gets_the_question_and_its_answer_is_paid(chat_as, model, rows, one_of_the_brand):
    order_id = one_of_the_brand["order_id"]
    chat = chat_as(one_of_the_brand["customer_id"])
    asked = say(chat, model, f"The green tea never came in {order_id}.",
                issue(MISSING, order_id=order_id, items=["green tea"]))
    assert asked["text"] == replies.which_item(MISSING, order_id) and refunds(rows, order_id) == []
    say(chat, model, "Sorry, the Green Valley Bananas.", issue(MISSING, items=["Green Valley Bananas"], about="P1"))
    assert refunds(rows, order_id) == []  # no answer: asked again
    say(chat, model, "The Green Valley one.", issue(MISSING, items=["Green Valley one"], about="P1"))
    assert len(refunds(rows, order_id)) == 1
