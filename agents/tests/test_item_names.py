"""the brand in an item's name says nothing of the product. "Green Valley Bananas" on an order whose only Green Valley
item is the coriander names nothing on it, so nothing is paid for the coriander. the brand still tells two lines apart
whose product fits alike, and names the one line of that brand when it is all the customer says."""

import pytest

from hivemind_agents import replies
from hivemind_agents.backend_client import BackendError
from hivemind_agents.capabilities import items
from hivemind_datagen.reference import BRANDS, PRODUCTS
from scripted import draft, issue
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


SOLD = list(dict.fromkeys(name for _, _, name, _, _, _ in PRODUCTS))  # what the business sells, as the backend lists it


def named(mentions, lines, sold=()):
    """the products named, without their brand and pack size; the mentions that name none; whether we must ask"""
    found, unmatched, unclear = items.claimed_lines(mentions, lines, list(sold))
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
    ("the little leaf baby wipes", "Baby Wipes"),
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
    assert items.claimed_lines(["greenfield"], [loose], []) == ([loose], [], False)
    assert items.claimed_lines(["greenfield butter"], [loose], []) == ([loose], [], False)
    del loose["brand"]
    assert items.claimed_lines(["butter"], [loose], []) == ([loose], [], False)


def test_no_product_is_taken_for_another_one_of_its_brand():
    """every line of the catalogue, against every other product written with that line's brand: it is taken for it only
    where the two products' own names are alike, as they are without the brand."""
    products = [(category, name, pack) for _, category, name, pack, _, _ in PRODUCTS]
    for category, name, pack in products:
        for brand in BRANDS[category]:
            one = line(brand, f"{name} ({pack})")
            assert named([f"{brand} {name}"], [one]) == ([name.split(" (")[0]], [], False)
            for other in {n for _, n, _ in products} - {name}:
                with_brand, without = (items.claimed_lines([m], [one], []) for m in (f"{brand} {other}", other))
                assert with_brand[2] or bool(with_brand[0]) == bool(without[0]), (other, one["name"])


# half a name, and a product the business sells that is not on the order


def product_line(name):
    _, category, _, pack, _, _ = next(p for p in PRODUCTS if p[2] == name)
    return line(BRANDS[category][0], f"{name} ({pack})")


def short(name):
    return name.split(" (")[0]


@pytest.mark.parametrize("mention, product", [
    ("amul butter", "Salted Butter"),  # a word the order does not know: the customer may mean another butter
    ("little leaf wet wipes", "Baby Wipes"),
    ("chana dal", "Toor Dal"),  # another dal: half its words fit, and the one that does not is no typo
    ("moong dal", "Toor Dal"),  # without the list of what is sold, only asked about
    ("cooking oil", "Sunflower Oil"),
])
def test_an_item_named_in_part_is_asked_about(mention, product):
    order = ORDER + [product_line("Toor Dal"), product_line("Sunflower Oil")]
    sold = [] if mention == "moong dal" else SOLD
    assert named([mention], order, sold) == ([product], [], True)


def test_no_product_is_paid_for_another_one_on_the_order():
    """every product the business sells, named on an order that holds one other product: never taken for it, and its
    own name always pays it. before, half the words were enough: moong dal paid as toor dal, toned milk as full cream
    milk, potatoes as salted potato chips (15 pairs)."""
    for _, _, mention, _, _, _ in PRODUCTS:
        assert named([short(mention)], [product_line(mention)], SOLD) == ([short(mention)], [], False), mention
        for other in SOLD:
            if short(other) != short(mention):
                found, unmatched, unclear = named([short(mention)], [product_line(other)], SOLD)
                assert not found or unclear, (mention, other)


@pytest.mark.parametrize("mention, on_order, expected", [
    ("moong dal", ["Toor Dal"], ([], ["moong dal"], False)),  # another product sold: not on the order
    ("toned milk", ["Full Cream Milk"], ([], ["toned milk"], False)),
    ("potatoes", ["Salted Potato Chips"], ([], ["potatoes"], False)),  # it is the potatoes' whole name
    ("salt", ["Salted Butter"], ([], ["salt"], False)),  # the salt fits as written, the butter only by its start
    ("salt", ["Salted Butter", "Iodised Salt"], (["Iodised Salt"], [], False)),
    ("potatoes", ["Potatoes", "Salted Potato Chips"], (["Potatoes"], [], False)),
    ("potato", ["Potatoes", "Salted Potato Chips"], (["Potatoes"], [], False)),
    ("potato chips", ["Potatoes", "Salted Potato Chips"], (["Salted Potato Chips"], [], False)),
    ("salted", ["Salted Butter", "Salted Potato Chips"], (["Salted Butter", "Salted Potato Chips"], [], True)),
    ("dal", ["Toor Dal"], (["Toor Dal"], [], False)),  # the moong dal fits no better
    ("milk", ["Full Cream Milk"], (["Full Cream Milk"], [], False)),  # nor the toned milk
    ("water", ["Tender Coconut Water"], (["Tender Coconut Water"], [], False)),
    ("coconut water", ["Packaged Water"], ([], ["coconut water"], False)),
    ("robusta bananas", ["Bananas (Robusta)"], (["Bananas"], [], False)),  # a word in brackets that is no pack size
])
def test_the_product_the_words_name_best_is_the_one_meant(mention, on_order, expected):
    order = [product_line(name) | {"line_no": i} for i, name in enumerate(on_order, 1)]
    assert named([mention], order, SOLD) == expected


def test_without_the_list_of_what_is_sold_only_the_order_is_weighed():
    assert named(["salt"], [product_line("Salted Butter")]) == (["Salted Butter"], [], False)


def test_no_list_of_what_is_sold_when_the_backend_cannot_say():
    class Down:
        def products(self):
            raise BackendError("listProducts: http 503")

    class Up:
        def products(self):
            return [{"product_id": "PRD-001", "name": "Toned Milk", "brand": "Sunrise Farms", "category": "dairy"}]

    assert items.sold_names(Down()) == [] and items.sold_names(Up()) == ["Toned Milk"]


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


@pytest.mark.parametrize("answer, kept", [("dragon fruit", False), ("Green Valley Bananas", False),
                                          ("the coriander", True)])
def test_an_answer_read_with_the_questions_own_order_answers_the_question(answer, kept):
    """the reading names the order we asked about, not the problem: still the answer, never a second problem"""
    result, _ = read(f"It was {answer} in {B}", ASKS_ITEM, issue(MISSING, order_id=B, items=[answer]))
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
    model.intakes += [draft(issues=issues)]
    chat.say(text)
    model.intakes.clear()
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
    asked = say(chat, model, f"The amul yogurt never came in {order_id}.",
                issue(MISSING, order_id=order_id, items=["amul yogurt"]))
    assert asked["text"] == replies.which_item(MISSING, order_id) and refunds(rows, order_id) == []
    say(chat, model, "Sorry, the Green Valley Bananas.", issue(MISSING, items=["Green Valley Bananas"], about="P1"))
    assert refunds(rows, order_id) == []  # no answer: asked again
    say(chat, model, "The Green Valley one.", issue(MISSING, items=["Green Valley one"], about="P1"))
    assert len(refunds(rows, order_id)) == 1


@pytest.fixture
def toor_not_moong(data):
    """a delivered order with toor dal and no moong dal"""
    for order in data.orders:
        names = [x["name"] for x in data.t["orders.order_lines"] if x["order_id"] == order["order_id"]]
        if (order["status"] == "DELIVERED" and order["order_id"] not in data.fault_orders
                and any("Toor Dal" in n for n in names) and not any("Moong Dal" in n for n in names)):
            return order
    raise AssertionError("no such order")


@pytest.mark.db
def test_nothing_is_paid_for_another_product_named_by_half_its_words(chat_as, model, rows, toor_not_moong):
    """the whole chat: "moong dal" on an order with toor dal paid the toor dal (165 rupees) before"""
    order_id = toor_not_moong["order_id"]
    say(chat_as(toor_not_moong["customer_id"]), model, f"The moong dal never came in {order_id}.",
        issue(MISSING, order_id=order_id, items=["moong dal"]))
    assert refunds(rows, order_id) == []
    (case,) = rows("select state from support.cases where order_id = %s", order_id)
    assert case["state"] == "AWAITING_HUMAN"


def test_items_not_on_the_order_get_a_word():
    assert replies.not_on_order("ORD-1", ["bananas"]) == (
        'You also named "bananas", which is not on order ORD-1, so nothing was done for it. If it was in another '
        "order, please tell me the item and that order.")
    assert replies.not_on_order("ORD-1", ["bananas", "moong dal", "tea"]).startswith(
        'You also named "bananas", "moong dal" and "tea", which are not on order ORD-1, so nothing was done for them.')


@pytest.mark.db
def test_an_item_not_on_the_order_named_beside_one_that_is_gets_a_word(chat_as, model, rows, one_of_the_brand):
    """before, the coriander was paid and the bananas went unmentioned"""
    order_id = one_of_the_brand["order_id"]
    reply = say(chat_as(one_of_the_brand["customer_id"]), model,
                f"The coriander and the bananas never came in {order_id}.",
                issue(MISSING, order_id=order_id, items=["coriander", "bananas"]))
    assert len(refunds(rows, order_id)) == 1
    assert replies.not_on_order(order_id, ["bananas"]) in reply["text"]


def test_which_item_asks_only_of_the_unclear_words_when_others_are_clear():
    assert replies.which_item_by(MISSING, "ORD-1", ["amul yogurt"]) == (
        'Which item did you mean by "amul yogurt" in order ORD-1? Tap it below, or type the name.')


def lines_value(rows, order_id, *names):
    (value,) = rows("select sum(unit_paise * qty) as v from orders.order_lines where order_id = %s and ("
                    + " or ".join(["name like %s"] * len(names)) + ")", order_id, *[f"%{n}%" for n in names])
    return value["v"]


@pytest.mark.db
@pytest.mark.parametrize("by", ["button", "typed"])
def test_an_item_already_clear_is_kept_when_another_is_asked_about(chat_as, model, rows, one_of_the_brand, by):
    """before, the answer to "which item?" replaced every item: the coriander, clear from the start, was lost"""
    order_id = one_of_the_brand["order_id"]
    chat = chat_as(one_of_the_brand["customer_id"])
    asked = say(chat, model, f"The coriander and the amul yogurt never came in {order_id}.",
                issue(MISSING, order_id=order_id, items=["coriander", "amul yogurt"]))
    assert asked["text"] == replies.which_item_by(MISSING, order_id, ["amul yogurt"])
    yogurt = next(c for c in asked["chips"] if "Greek Yogurt" in c["text"])
    if by == "button":
        chat.press(yogurt)
        model.intakes.clear()
    else:
        say(chat, model, "I meant the greek yogurt.", issue(MISSING, items=["greek yogurt"], about="P1"))
    assert sum(refunds(rows, order_id)) == lines_value(rows, order_id, "Coriander", "Greek Yogurt")


# a refund this chat made, asked about later


def test_the_prompt_puts_a_refund_of_this_chat_in_scope_and_one_from_outside_out():
    from hivemind_agents.capabilities.intake import SYSTEM
    assert "asking where a refund promised outside this chat is" in SYSTEM
    assert 'Asking about a refund for a problem listed under "Problems this chat is about" is in scope' in SYSTEM
    assert "already promised refund" not in SYSTEM


@pytest.mark.db
def test_when_will_i_get_the_money_after_a_refund_here_says_how_it_stands(chat_as, model, rows, one_of_the_brand):
    """before, a model following the prompt could read it as out of scope and give the fixed reply"""
    order_id = one_of_the_brand["order_id"]
    chat = chat_as(one_of_the_brand["customer_id"])
    say(chat, model, f"The coriander never came in {order_id}.", issue(MISSING, order_id=order_id, items=["coriander"]))
    (paid,) = refunds(rows, order_id)
    reply = say(chat, model, "When will I get the money?", issue(MISSING, about="P1", wants="update"))
    assert reply["text"].startswith("It's done:") and replies.rupees(paid) in reply["text"]
    assert refunds(rows, order_id) == [paid]


# items named in hindi, and words not known here
GREENS = [line("Green Valley", "Onions (1 kg)", 1), line("Green Valley", "Potatoes (1 kg)", 2),
          line("Green Valley", "Tomatoes (500 g)", 3), line("Green Valley", "Coriander Leaves (100 g)", 4),
          line("Green Valley", "Bananas (Robusta) (6 pcs)", 5), line("Sunrise Farms", "Thick Curd (400 g)", 6),
          line("Hearth & Grain", "Toor Dal (1 kg)", 7), line("Sunrise Farms", "Toned Milk (500 ml)", 8),
          line("DailyFresh", "Full Cream Milk (1 l)", 9)]


@pytest.mark.parametrize("mention, product", [
    ("pyaz", "Onions"), ("pyaaz", "Onions"), ("pyaz ka packet", "Onions"), ("aloo", "Potatoes"),
    ("tamatar", "Tomatoes"), ("dhaniya", "Coriander Leaves"), ("kela", "Bananas"), ("kele", "Bananas"),
    ("dahi", "Thick Curd"), ("arhar dal", "Toor Dal"), ("Green Valley pyaz", "Onions")])
def test_an_item_named_in_hindi_names_its_line(mention, product):
    assert named([mention], GREENS, SOLD) == ([product], [], False)


def test_milk_in_hindi_with_two_milks_on_the_order_is_asked_about():
    assert named(["doodh"], GREENS, SOLD) == (["Toned Milk", "Full Cream Milk"], [], True)


def test_a_model_that_writes_the_english_name_keeps_the_item():
    assert items.in_words(["onions"], "pyaz nahi aaya") and items.same_item("pyaz", "Onions")
    assert not items.in_words(["potatoes"], "pyaz nahi aaya")


def test_words_not_known_here_are_told_apart_from_items_not_on_the_order():
    unknown = ["bhutta", "amul", "chai patti", "gobi", "Kiran Foods"]  # a brand of none of the order's lines
    known = ["bananas", "moong dal", "eggs", "pyaz", "salt", "Green Valley"]
    assert items.unknown(unknown + known, GREENS, SOLD) == unknown
    assert items.unknown(["bhutta", "eggs"], GREENS, []) == ["bhutta", "eggs"]  # nothing sold to weigh: both unknown


@pytest.fixture
def with_onions(data):
    """a delivered order with one onion line"""
    for order in data.orders:
        names = [x["name"] for x in data.t["orders.order_lines"] if x["order_id"] == order["order_id"]]
        if (order["status"] == "DELIVERED" and order["order_id"] not in data.fault_orders
                and len([n for n in names if "Onions" in n]) == 1 and len(set(names)) > 1):
            return order
    raise AssertionError("no such order")


@pytest.mark.db
def test_an_item_named_in_hindi_is_paid(chat_as, model, rows, with_onions):
    """before, "pyaz" named no line: no question, and the case went to a person"""
    order_id = with_onions["order_id"]
    say(chat_as(with_onions["customer_id"]), model, f"{order_id} mein pyaz nahi aaya",
        issue(MISSING, order_id=order_id, items=["pyaz"]))
    assert len(refunds(rows, order_id)) == 1


@pytest.mark.db
def test_a_word_not_known_here_gets_which_item_and_the_answer_is_paid(chat_as, model, rows, with_onions):
    order_id = with_onions["order_id"]
    chat = chat_as(with_onions["customer_id"])
    asked = say(chat, model, f"{order_id} mein bhutta nahi aaya", issue(MISSING, order_id=order_id, items=["bhutta"]))
    assert asked["kind"] == "ask_items" and asked["text"] == replies.which_item(MISSING, order_id)
    assert refunds(rows, order_id) == []
    chat.press(next(c for c in asked["chips"] if "Onions" in c["text"]))
    assert len(refunds(rows, order_id)) == 1


# words on the state an item came in, its pack or how many


@pytest.mark.parametrize("mention", ["damaged coriander", "coriander bunch", "the damaged coriander bunch",
                                     "missing coriander packet", "two bunches of coriander", "that rotten coriander",
                                     "dhaniya ki gaddi", "kharab dhaniya", "Green Valley coriander bundle",
                                     "soggy block of coriander"])
def test_an_item_is_named_whatever_state_or_pack_it_is_said_with(mention):
    assert named([mention], ORDER, SOLD) == (["Coriander Leaves"], [], False)


@pytest.mark.parametrize("mention, expected", [
    ("damaged bananas", ([], ["damaged bananas"], False)),  # still not on the order
    ("a tray of eggs", ([], ["a tray of eggs"], False)),
    ("damaged amul butter", (["Salted Butter"], [], True)),  # still asked about
    ("bags of coriander", (["Coriander Leaves"], [], True)),  # garbage bags are sold: the word may name them
])
def test_a_word_left_out_makes_no_item_of_another(mention, expected):
    assert named([mention], ORDER, SOLD) == expected


def test_a_state_or_pack_word_changes_no_products_name():
    """each of the words beside every product the business sells, on an order with that product or another: read as the
    product's name alone, and never taken for the other."""
    products = {name: product_line(name) for name in SOLD}
    used = {w for name in SOLD for w in items.words(name)}
    for word in sorted(items.ASIDE):
        for name, one in products.items():
            other = products[SOLD[(SOLD.index(name) + len(word)) % len(SOLD)]]
            for lines in ([one], [other]):
                plain = named([short(name)], lines, SOLD)
                got = named([f"{word} {short(name)}"], lines, SOLD)
                assert got == (plain[0], [f"{word} {short(name)}"] if plain[1] else [], plain[2]) or (
                    items._one(word) in used and (got[2] or not got[0])), (word, name)


def test_a_word_that_is_part_of_a_products_name_counts():
    fish = line("Kiran Foods", "Fish (1 kg)", 1)
    assert named(["tin fish"], [fish], ["Tin Fish", "Fish"]) == ([], ["tin fish"], False)
    assert named(["tin fish"], [fish], ["Fish"]) == (["Fish"], [], False)
    assert named(["tin fish"], [fish]) == (["Fish"], [], True)  # what is sold is not known: asked about


@pytest.mark.parametrize("mention, on_order", [("broken wheat", "Whole Wheat Atta"), ("broken rice", "Basmati Rice"),
                                               ("cracked wheat", "Whole Wheat Atta"), ("toilet roll", "Toilet Cleaner"),
                                               ("sour cream", "Full Cream Milk"), ("cup noodles", "Instant Noodles")])
def test_a_kind_of_product_is_no_state_or_pack(mention, on_order):
    """not sold here, so never on an order: what they name is asked about, not paid as what is alike"""
    found, _, unclear = named([mention], [product_line(on_order)], SOLD)
    assert unclear or not found


@pytest.mark.parametrize("mention, names", [("damaged item", False), ("the missing one", False), ("a packet", False),
                                            ("damaged eggs", True), ("bhutta", True)])
def test_a_state_or_pack_alone_names_nothing(mention, names):
    assert items.names_something(mention) is names


def test_two_items_in_the_same_state_are_two_items():
    assert not items.same_item("coriander bunch", "mint bunch") and items.same_item("damaged eggs", "missing eggs")


@pytest.mark.db
@pytest.mark.parametrize("mention", ["coriander bunch", "missing coriander packet", "damaged coriander bunch"])
def test_an_item_said_with_its_state_or_pack_is_paid_as_the_item(mention, chat_as, model, rows, one_of_the_brand):
    """the whole chat: before, the first two got "which item?" and the third went to a person"""
    order_id = one_of_the_brand["order_id"]
    say(chat_as(one_of_the_brand["customer_id"]), model, f"The {mention} never came in {order_id}.",
        issue(MISSING, order_id=order_id, items=[mention]))
    assert len(refunds(rows, order_id)) == 1
