"""the investigators: the checks a plan may hold and the scheduler may run. each only reads, and posts its findings with
proof to the case board. promotions keeps its own short path; the policy provider feeds the deciding steps, not the
board."""

from hivemind_agents.capabilities import (delivery_investigator, history_analyst, inventory_investigator,
                                          media_analyst, order_investigator, payment_investigator,
                                          risk_investigator)
from hivemind_agents.capabilities.registry import Capability

CHECKS: dict[str, Capability] = {c.name: c for c in (
    order_investigator.CAPABILITY,
    delivery_investigator.CAPABILITY,
    payment_investigator.CAPABILITY,
    inventory_investigator.CAPABILITY,
    history_analyst.CAPABILITY,
    risk_investigator.CAPABILITY,
    media_analyst.CAPABILITY,
)}
