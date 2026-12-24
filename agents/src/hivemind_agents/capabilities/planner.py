"""the check planner: the fixed list of checks each kind of problem gets, made before any of them runs. plain code.

every case of one kind gets the same checks, so what is looked at never depends on a model's mood; the media check
joins when the customer sent photos. an order id comes from the issue only. a check needs its params in the issue and
its scopes on the case token: when one of the list cannot run, none does, and the case waits for a person.
"""

from hivemind_agents.capabilities.registry import Capability
from hivemind_agents.contracts import Issue, Plan, Task

# the case types not listed here are not investigated. a quality case reads the store's records too: a damaged-stock
# incident before packing proves the damage
CHECKS = {
    "item_missing_or_wrong": ("order", "inventory_store", "delivery", "customer_history", "risk"),
    "quality": ("order", "inventory_store", "delivery", "customer_history", "risk"),
    "refund": ("order", "payment", "customer_history", "risk"),
    "payment_failed": ("payment", "customer_history", "risk"),
}
# a check that needs another's finding waits for it: risk reads the history and the claimed value from the board
NEEDS = {"risk": ("customer_history", "order")}


def checks_for(case_type: str, issue: Issue) -> tuple[str, ...]:
    """the checks this case gets: its type's, and the media check when the customer sent photos."""
    names = CHECKS.get(case_type, ())
    return names + ("media",) if names and issue.photo_ids else names


def _value(param: str, issue: Issue) -> str | None:
    """what a check is given for a param: always from the issue."""
    if param == "order_id":
        return issue.order_id
    if param == "photos":
        return ",".join(issue.photo_ids) or None
    return None


def _cannot_run(name: str, issue: Issue, registry: dict[str, Capability], scopes: set[str]) -> str | None:
    check = registry.get(name)
    if check is None:
        return "not a registered check"
    lacking = check.scopes - scopes
    if lacking:
        return f"needs a scope the case token does not carry: {', '.join(sorted(lacking))}"
    absent = [param for param in check.params if _value(param, issue) is None]
    return f"no {absent[0]} in this issue" if absent else None


def plan_for(case_type: str, issue: Issue, registry: dict[str, Capability], scopes: set[str]) -> Plan:
    """the plan of one case: its checks in order, each with what it waits for, or why they cannot all run."""
    names = checks_for(case_type, issue)
    if not names:
        return Plan(missing=[f"no checks for {case_type}"])
    missing = [f"{name}: {why}" for name in names if (why := _cannot_run(name, issue, registry, scopes))]
    if missing:
        return Plan(missing=missing)
    ids = {name: f"c{i}" for i, name in enumerate(names, 1)}
    return Plan(tasks=[Task(task_id=ids[name], capability=name,
                            params={param: _value(param, issue) for param in registry[name].params},
                            depends_on=[ids[need] for need in NEEDS.get(name, ()) if need in ids])
                       for name in names])
