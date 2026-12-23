"""who wins when two findings disagree (first row): records of the business's own systems over
signals derived from them or read from free text. plain code, no model.

- a record: what a system wrote when it happened. the order and its lines, the store's packing scans, bags, stock
  events and incident log, the delivery trip and its handover (otp, bags handed over), the payments.
- a derived signal: what someone worked out or read. a label a model gave a free-text note or a photo, a gps
  reading of the trip (late, stopped, too few points), the customer's history and risk.

two records that disagree are a conflict: one more check round may settle it, else a person looks. a record and a
derived signal that disagree: the record wins, and the case is no longer in conflict (the reviewer still looks,
at its gate). two derived signals that disagree say nothing about the facts: no conflict. a finding of a
kind not listed here counts as a record, so it can only ever send a case to a person.

one pair of records only looks like a conflict: an order or a trip marked DELIVERED, and a handover with a bag
short. the status says the partner finished the trip, not that every bag was handed over, so both are true.
"""

from hivemind_agents.contracts import Finding

DERIVED = {
    "delivery.partner_note",     # a model's label of the partner's free text
    "delivery.late", "delivery.partner_stopped", "delivery.gps_missing",  # read from gps points
    "history.profile", "risk.assessment",
    "media.photo",               # a model's reading of the customer's photo
    "media.photo_reused",        # a fingerprint match: two pictures alike, not a record of what happened
}

# the checks that read records an open conflict can be settled by, in the order they are asked for
SETTLERS = ("delivery", "inventory_store", "order", "media")


SAYS_DELIVERED = ("order.status", "delivery.trip")


def delivered_with_a_bag_short(pair: list[Finding]) -> bool:
    """the pair is a handover and a record that only says the trip ended."""
    others = [f for f in pair if f.type != "delivery.handover"]
    return (len(others) == 1 and others[0].type in SAYS_DELIVERED and others[0].facts.get("status") == "DELIVERED")


def is_record(finding: Finding) -> bool:
    return finding.type not in DERIVED


def settle(conflicts: list[dict], board: list[Finding], bag_short: bool = False) -> tuple[list[dict], list[dict]]:
    """(conflicts left open, conflicts settled). each conflict names two finding ids; one not on the board stays
    open (a person looks). bag_short: fewer bags were handed over than packed."""
    by_id = {f.finding_id: f for f in board}
    left, settled = [], []
    for c in conflicts:
        pair = [by_id.get(i) for i in c["finding_ids"]]
        if len(pair) != 2 or None in pair:
            left.append(c)
            continue
        records = [f for f in pair if is_record(f)]
        if bag_short and delivered_with_a_bag_short(pair):
            settled.append({**c, "rule": "delivered_with_a_bag_short", "kept": None})
        elif len(records) == 2:
            left.append(c)
        elif len(records) == 1:
            settled.append({**c, "rule": "record_wins", "kept": records[0].finding_id})
        else:
            settled.append({**c, "rule": "neither_is_a_record", "kept": None})
    return left, settled
