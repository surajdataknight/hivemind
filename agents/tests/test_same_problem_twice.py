"""one problem said twice in a message is worked once, with every item of both: before, the second's items were lost
("the coriander never came in ORD-1. the yogurt from ORD-1 is missing too" claimed the coriander only)."""

import pytest

from hivemind_agents.capabilities.intake import fold_same
from hivemind_agents.contracts import Issue
from scripted import issue
from test_item_names import MISSING, one_of_the_brand, refunds, say  # noqa: F401 (a fixture)


def one(case_type="item_missing_or_wrong", **kwargs) -> Issue:
    return Issue(case_type=case_type, **kwargs)


def test_the_same_problem_twice_is_one_with_every_item():
    (folded,) = fold_same([one(order_id="ORD-1", items_mentioned=["coriander"]),
                           one(order_id="ORD-1", items_mentioned=["yogurt", "coriander"], photo_ids=["ATT-1"])])
    assert folded.items_mentioned == ["coriander", "yogurt"] and folded.photo_ids == ["ATT-1"]


def test_a_flag_or_a_doubt_about_cancelling_stays():
    (folded,) = fold_same([one(order_id="ORD-1", items_mentioned=["coriander"]),
                           one(order_id="ORD-1", items_mentioned=["yogurt"], injection_suspect="instructions")])
    assert folded.injection_suspect == "instructions"
    (cancel,) = fold_same([one("cancellation", order_id="ORD-1"), one("cancellation", order_id="ORD-1", to_confirm=True)])
    assert cancel.to_confirm


@pytest.mark.parametrize("other", [
    one(order_id="ORD-2", items_mentioned=["yogurt"]),  # another order
    one(latest_order=True, items_mentioned=["yogurt"]),  # an order named another way: may be another order
    one("quality", order_id="ORD-1", items_mentioned=["yogurt"]),  # another kind of problem
    one(order_id="ORD-1", items_mentioned=["yogurt"], wants="disagrees", follows="CASE-0123456789AB"),
])
def test_problems_that_may_differ_stay_apart(other):
    assert len(fold_same([one(order_id="ORD-1", items_mentioned=["coriander"]), other])) == 2


@pytest.mark.db
def test_both_items_of_one_problem_said_twice_are_claimed(chat_as, model, rows, one_of_the_brand):
    order_id = one_of_the_brand["order_id"]
    say(chat_as(one_of_the_brand["customer_id"]), model,
        f"The coriander never came in {order_id}. The yogurt from {order_id} is missing too.",
        issue(MISSING, order_id=order_id, items=["coriander"]), issue(MISSING, order_id=order_id, items=["yogurt"]))
    (case,) = rows("select state from support.cases where order_id = %s", order_id)
    (value,) = rows("select sum(unit_paise * qty) as v from orders.order_lines where order_id = %s and "
                    "(name like %s or name like %s)", order_id, "%Coriander%", "%Greek Yogurt%")
    assert sum(refunds(rows, order_id)) == value["v"], case["state"]
