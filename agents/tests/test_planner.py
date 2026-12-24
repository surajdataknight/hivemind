"""the check planner on its own: the checks each kind of case gets, what waits for what, and when no check may run at
all. no database, and no model anywhere."""

import pytest

from hivemind_agents.capabilities import planner
from hivemind_agents.capabilities.identity import SCOPES
from hivemind_agents.capabilities.investigators import CHECKS
from hivemind_agents.capabilities.registry import Capability
from hivemind_agents.contracts import Issue

ORDER = "ORD-100001"
PHOTO = "ATT-00000001"
MISSING = planner.CHECKS["item_missing_or_wrong"]
SCOPE = set(SCOPES)


def issue(order_id=ORDER, photo_ids=(), case_type="item_missing_or_wrong") -> Issue:
    return Issue(case_type=case_type, order_id=order_id, items_mentioned=["butter"], photo_ids=list(photo_ids))


def cap(name, params=("order_id",), scopes=("orders:read:self",)) -> Capability:
    return Capability(name=name, description=f"checks {name}", params=params, scopes=frozenset(scopes),
                      run=lambda task, check: [])


def registry(*names) -> dict[str, Capability]:
    return {name: cap(name) for name in names or MISSING}


def names(plan) -> list[str]:
    return [t.capability for t in plan.tasks]


def waits(plan) -> dict[str, list[str]]:
    by_id = {t.task_id: t.capability for t in plan.tasks}
    return {t.capability: [by_id[d] for d in t.depends_on] for t in plan.tasks if t.depends_on}


@pytest.mark.parametrize("case_type", sorted(planner.CHECKS))
@pytest.mark.parametrize("photos", [(), (PHOTO,)])
def test_every_kind_of_case_gets_its_whole_list_from_the_real_checks(case_type, photos):
    plan = planner.plan_for(case_type, issue(case_type=case_type, photo_ids=photos), CHECKS, SCOPE)
    assert plan.runnable and plan.missing == []
    assert names(plan) == [*planner.CHECKS[case_type], *(["media"] if photos else [])]
    assert len({t.task_id for t in plan.tasks}) == len(plan.tasks)
    ids = {t.task_id for t in plan.tasks}
    assert all(set(t.depends_on) <= ids for t in plan.tasks)
    assert all(t.params.get("order_id", ORDER) == ORDER for t in plan.tasks)


def test_the_same_case_always_gets_the_same_plan():
    first = planner.plan_for("quality", issue(case_type="quality"), CHECKS, SCOPE)
    assert planner.plan_for("quality", issue(case_type="quality"), CHECKS, SCOPE) == first


def test_only_risk_waits_and_only_for_the_history_and_the_order():
    plan = planner.plan_for("item_missing_or_wrong", issue(), registry(), SCOPE)
    assert waits(plan) == {"risk": ["customer_history", "order"]}


def test_without_an_order_check_risk_waits_for_the_history_only():
    plan = planner.plan_for("payment_failed", issue(), registry("payment", "customer_history", "risk"), SCOPE)
    assert waits(plan) == {"risk": ["customer_history"]}


def test_the_photos_a_check_is_given_are_the_issues():
    plan = planner.plan_for("item_missing_or_wrong", issue(photo_ids=[PHOTO, "ATT-00000002"]), CHECKS, SCOPE)
    assert plan.tasks[-1].params == {"order_id": ORDER, "photos": f"{PHOTO},ATT-00000002"}


def test_one_check_that_is_not_registered_stops_them_all_and_is_named():
    plan = planner.plan_for("item_missing_or_wrong", issue(), registry("order", "delivery", "customer_history", "risk"),
                            SCOPE)
    assert not plan.runnable and plan.tasks == []
    assert plan.missing == ["inventory_store: not a registered check"]


def test_one_check_the_token_may_not_run_stops_them_all_and_names_the_scope():
    reg = {**registry(), "risk": cap("risk", scopes=("media:read:self", "orders:read:self"))}
    plan = planner.plan_for("item_missing_or_wrong", issue(), reg, SCOPE - {"media:read:self"})
    assert plan.tasks == []
    assert plan.missing == ["risk: needs a scope the case token does not carry: media:read:self"]


def test_with_no_order_in_the_issue_no_check_runs():
    plan = planner.plan_for("item_missing_or_wrong", issue(order_id=None), registry(), SCOPE)
    assert plan.tasks == [] and plan.missing == [f"{name}: no order_id in this issue" for name in MISSING]


@pytest.mark.parametrize("photos", [(), (PHOTO,)])
def test_a_kind_of_case_with_no_list_is_not_investigated(photos):
    plan = planner.plan_for("cancellation", issue(photo_ids=photos), CHECKS, SCOPE)
    assert not plan.runnable and plan.missing == ["no checks for cancellation"]
