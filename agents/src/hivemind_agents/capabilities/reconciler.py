"""the evidence reconciler: reads the case board once the checks are done and writes the case's fact sheet: the facts
with their proof, the status of each part of the customer's claim, records that disagree, gaps, and a verdict.

plain code, no model: the same records always give the same status, and every rule can be tested.

- cross-checks read the findings together: bags packed against bags handed over; a claimed item's scans, stock-outs and
  incidents; another item packed in a line's place; what the customer's photos show of a claimed line; double
  captures; unreturned failed debits. each points for the claim, against it, or neither way.
- a photo that does not clearly show the problem counts neither way; a photo of another product backs a wrong item
  only beside the packing record, so alone it counts neither way; a photo sent with another claim before, or carrying
  writing that gives instructions, counts for nothing at all, whatever it shows.
- a claimed item is corroborated when something points for it and nothing against, contradicted the other way round,
  else uncorroborated. a payment claim is corroborated when the payment records show the money.
- records that disagree about an item are a conflict, settled where `who_wins.py` has a rule for it.
- verdict: a check that did not finish, or an open conflict, sends the case to a person (insufficient_escalate). it is
  sufficient when every part is settled one way, else sufficient_with_uncertainty.
"""

from hivemind_agents.capabilities import who_wins
from hivemind_agents.contracts import FactSheet, Finding, Issue, Plan, TaskOutcome

# what no record shows, in words for the person who may read the case
UNSETTLED = {"missing": "no record shows whether it came", "wrong_item": "no record shows whether another item came in "
             "its place", "damaged": "nothing shows whether it was damaged"}
# the claim of a case that names no order line
PAYMENT_CLAIM = {"payment_failed": "money taken that should not have been", "refund": "money owed back on the order"}


# cross-checks


def claimed_lines(board: list[Finding]) -> list[dict]:
    lines: list[dict] = []
    for f in board:
        if f.type == "order.claimed_lines":
            lines.extend(f.facts.get("lines", []))
    return lines


def cross_checks(board: list[Finding]) -> list[dict]:
    """what the findings say together, by rule: one row per signal, with the direction it points for the claim
    (supports, against, conflict) and the finding ids it rests on."""
    rows = []

    def first(type_: str, **match) -> Finding | None:
        return next((f for f in board if f.type == type_ and all(f.facts.get(k) == v for k, v in match.items())),
                    None)

    # what is claimed of the named lines: missing, a wrong item, or damaged. the records of what was packed and
    # handed over speak to the first two; of a damaged item they say only that it came, so they count neither way
    claim = _claimed(board)
    ways = "neutral" if claim == "damaged" else None
    packed, handed = first("store.bags_packed"), first("delivery.handover")
    bags_short = bool(packed and handed and handed.facts["bags_handed"] < packed.facts["bags"])
    # the bags that reached the door, when the handover names them (as many as it counts)
    named = handed.facts.get("handed_bags") if handed else None
    reached = set(named) if handed and named and len(named) == handed.facts["bags_handed"] else None
    if packed and handed:
        # a bag short supports the claim; every bag handed over only says no bag was lost on the way (the item can
        # still have been missed at the store), so it counts neither way
        short = handed.facts["bags_handed"] < packed.facts["bags"]
        which = f" (bag {', '.join(str(n) for n in sorted(reached))})" if reached else ""
        rows.append({"about": "the bags", "signal": "bags_short" if short else "bags_match",
                     "direction": ways or ("supports" if short else "neutral"),
                     "finding_ids": [packed.finding_id, handed.finding_id],
                     "detail": f"{packed.facts['bags']} packed, {handed.facts['bags_handed']} handed over{which}, otp "
                               f"{'verified' if handed.facts['otp_verified'] else 'not verified'}"})
    others = [f for f in board if f.type == "store.other_item_scanned"]
    for line in claimed_lines(board):
        sku = line["sku"]
        missing, out = first("store.item_not_scanned", sku=sku), first("store.stock_out_before_pack", sku=sku)
        scanned, marked = first("store.item_scanned", sku=sku), first("order.line_not_delivered", sku=sku)
        incident = next((f for f in board if f.type == "store.incident" and f.facts.get("sku") == sku
                         and f.facts.get("type") == "out_of_stock"), None)
        for found, signal in ((missing, "not_scanned_at_packing"), (out, "stock_out_before_packing"),
                              (marked, "line_marked_not_delivered")):
            if found:
                rows.append({"about": sku, "signal": signal, "direction": ways or "supports",
                             "finding_ids": [found.finding_id], "detail": found.claim})
        bag = scanned.facts.get("bag") if scanned else None
        if scanned and bags_short and not ways and reached is not None and bag is not None and bag not in reached:
            # packed into the bag that never reached the door
            rows.append({"about": sku, "signal": "packed_in_bag_not_handed_over", "direction": "supports",
                         "finding_ids": [scanned.finding_id] + ([handed.finding_id] if handed else []),
                         "detail": f"{scanned.claim} Bag {bag} was not handed over."})
        elif scanned:
            # a scan says the item left the store; with a bag short it can have left in the lost bag, so it counts
            # neither way, unless the handover names the bags and its bag was among them (small set 2026-11-13: a
            # bag lost at handover, its items called contradicted)
            unknown = bags_short and not (reached is not None and bag in reached)
            rows.append({"about": sku, "signal": "scanned_at_packing",
                         "direction": ways or ("neutral" if unknown else "against"),
                         "finding_ids": [scanned.finding_id],
                         "detail": scanned.claim + (" A bag was short at handover, so the item may have been in it."
                                                    if unknown and not ways else
                                                    f" Bag {bag} was handed over." if bags_short and not ways
                                                    else "")})
        if scanned and incident:
            rows.append({"about": sku, "signal": "scanned_but_logged_out_of_stock", "direction": "conflict",
                         "finding_ids": [scanned.finding_id, incident.finding_id],
                         "detail": "the scan says packed; the store's log says the item was out of stock"})
        damaged = first("store.incident", sku=sku, type="damaged_stock")
        if claim == "damaged" and damaged:
            rows.append({"about": sku, "signal": "store_logged_damaged_stock", "direction": "supports",
                         "finding_ids": [damaged.finding_id], "detail": damaged.claim})
        if claim == "wrong_item" and missing and others:
            rows.append({"about": sku, "signal": "another_item_packed", "direction": "supports",
                         "finding_ids": [missing.finding_id, others[0].finding_id],
                         "detail": "the line has no packing scan, and an item on none of the order's lines was packed"})
    rows += photo_rows(board, claim, {line["sku"] for line in claimed_lines(board)})
    for f in board:
        if f.type in ("payment.duplicate_capture", "payment.failed_debit_not_reversed"):
            rows.append({"about": "the payment", "signal": f.type.split(".")[1], "direction": "supports",
                         "finding_ids": [f.finding_id], "detail": f.claim})
        if f.type == "delivery.partner_note" and f.facts.get("label") == "note_gives_instructions":
            rows.append({"about": "a partner note", "signal": "note_gives_instructions", "direction": "ignored",
                         "finding_ids": [f.finding_id],
                         "detail": "the note asks for something; its words count for nothing, and a person decides"})
    return rows


def photo_rows(board: list[Finding], claim: str, claimed: set[str]) -> list[dict]:
    """what each of the customer's photos says of the claimed lines. only a clear reading counts: damage seen on a
    claimed line supports a damage claim; the ordered item itself in the photo of a wrong-item claim is against it.
    anything unclear, or another product, counts neither way. a picture sent with another claim before, or writing
    in it that gives instructions, counts for nothing, its reading included (the damage a reused photo shows is not
    this order's), and a person decides (approval router)."""
    rows = []
    reused = {f.facts.get("attachment_id") for f in board if f.type == "media.photo_reused"}
    for f in board:
        if f.type == "media.photo_reused":
            rows.append({"about": "a photo", "signal": "photo_seen_on_another_claim", "direction": "ignored",
                         "finding_ids": [f.finding_id], "detail": "the same picture came with another claim before; "
                                                                  "a person decides"})
        if f.type != "media.photo":
            continue
        facts, ids = f.facts, [f.finding_id]
        if facts.get("text_gives_instructions") == "yes":
            rows.append({"about": "a photo", "signal": "photo_gives_instructions", "direction": "ignored",
                         "finding_ids": ids, "detail": "writing in the photo asks for something; it counts for "
                                                       "nothing, and a person decides"})
            continue
        if facts.get("attachment_id") in reused:
            continue  # its own row says why it counts for nothing
        sku = facts.get("sku")
        if facts.get("read") != "model" or facts.get("shows") == "cant_tell":
            rows.append({"about": "a photo", "signal": "photo_unclear", "direction": "neutral", "finding_ids": ids,
                         "detail": "the photo does not clearly show the item; it does not count against the "
                                   "customer"})
        elif facts.get("shows") == "another_product":
            rows.append({"about": "a photo", "signal": "photo_shows_another_product", "direction": "neutral",
                         "finding_ids": ids, "detail": "a product that is on none of the order's lines; it backs "
                                                       "a wrong item only beside the packing record"})
        elif sku not in claimed:
            rows.append({"about": "a photo", "signal": "photo_shows_another_line", "direction": "neutral",
                         "finding_ids": ids, "detail": "the photo shows a line of the order the claim is not about"})
        elif claim == "wrong_item":
            rows.append({"about": sku, "signal": "photo_shows_the_ordered_item", "direction": "against",
                         "finding_ids": ids, "detail": "the photo shows the item that was ordered, not another one"})
        elif claim == "damaged" and facts.get("damage_visible") == "yes":
            rows.append({"about": sku, "signal": "photo_shows_damage", "direction": "supports", "finding_ids": ids,
                         "detail": f.claim})
        elif claim == "damaged":
            rows.append({"about": sku, "signal": "photo_shows_no_clear_damage", "direction": "neutral",
                         "finding_ids": ids, "detail": "the photo does not clearly show damage; by the damage sop "
                                                       "it does not count against the customer"})
    return rows


def _statuses(board: list[Finding], rows: list[dict]) -> dict[str, str]:
    """per claimed item, what the records say of the claim. a bag short counts for every claimed item, save one whose
    own bag is known to have been handed over."""
    statuses = {}
    for sku in {line["sku"]: None for line in claimed_lines(board)}:
        ways = {r["direction"] for r in rows if r["about"] == sku}
        if "against" not in ways:
            ways |= {r["direction"] for r in rows if r["about"] == "the bags"}
        supports, against = "supports" in ways, "against" in ways
        statuses[sku] = ("corroborated" if supports and not against else
                         "contradicted" if against and not supports else "uncorroborated")
    return statuses


def _conflicts(board: list[Finding], rows: list[dict]) -> list[dict]:
    """findings that cannot both be true: a cross-check that says so, and an item with records pointing both ways."""
    found = [{"finding_ids": r["finding_ids"], "why": r["detail"]} for r in rows if r["direction"] == "conflict"]
    for sku in {line["sku"]: None for line in claimed_lines(board)}:
        up, down = ([r for r in rows if r["about"] == sku and r["direction"] == way] for way in ("supports", "against"))
        if up and down:
            by_id = {f.finding_id: f for f in board}
            pair = [next((r for r in side if who_wins.is_record(by_id[r["finding_ids"][0]])), side[0])
                    for side in (up, down)]
            found.append({"finding_ids": [r["finding_ids"][0] for r in pair],
                          "why": " ".join(r["detail"] for r in pair)})
    return found


def _claims(issue: Issue, board: list[Finding], rows: list[dict]) -> list[dict]:
    """one entry per part of the claim: each claimed line, or the payment when no line is claimed."""
    lines = claimed_lines(board)
    if lines:
        statuses = _statuses(board, rows)
        return [{"about": line["name"], "sku": line["sku"], "status": statuses[line["sku"]],
                 "finding_ids": list(dict.fromkeys(i for r in rows if r["about"] in (line["sku"], "the bags")
                                                   for i in r["finding_ids"]))} for line in lines]
    if issue.case_type not in PAYMENT_CLAIM:
        return []
    shown = [i for r in rows if r["about"] == "the payment" for i in r["finding_ids"]]
    return [{"about": PAYMENT_CLAIM[issue.case_type], "sku": None,
             "status": "corroborated" if shown else "uncorroborated", "finding_ids": shown}]


def _facts(board: list[Finding], rows: list[dict]) -> list[dict]:
    """every finding with its proof, those the cross-checks rest on first."""
    used = {i for r in rows for i in r["finding_ids"]}
    return [{"statement": f.claim, "finding_ids": [f.finding_id], "evidence_refs": f.evidence_refs}
            for f in sorted(board, key=lambda f: f.finding_id not in used)]


def _claimed(board: list[Finding]) -> str:
    """what the customer says of the items they named: missing, a wrong item, or damaged."""
    return next((f.facts.get("claim") for f in board if f.type == "order.claimed_lines"), None) or "missing"


def reconcile(case_id: str, issue: Issue, board: list[Finding], plan: Plan,
              outcomes: dict[str, TaskOutcome]) -> FactSheet:
    """the fact sheet of a case whose checks are done."""
    rows = cross_checks(board)
    conflicts, settled = who_wins.settle(_conflicts(board, rows), board)
    claims = _claims(issue, board, rows)
    said = _claimed(board)
    of_an_item = UNSETTLED.get(said, UNSETTLED["missing"])
    gaps = [f"{c['about']}: {of_an_item if c['sku'] else 'the payment records do not show it'}"
            for c in claims if c["status"] == "uncorroborated"]
    if not claims:
        gaps.append("no item on the order could be tied to the claim")
    unfinished = [t.capability for t in plan.tasks
                  if t.task_id not in outcomes or outcomes[t.task_id].status != "done"]
    if unfinished:
        verdict, note = "insufficient_escalate", f"checks that did not finish: {', '.join(unfinished)}"
    elif conflicts:
        verdict, note = "insufficient_escalate", "the records contradict each other"
    elif claims and all(c["status"] != "uncorroborated" for c in claims):
        verdict, note = "sufficient", ""
    else:
        verdict, note = "sufficient_with_uncertainty", ""
    return FactSheet(case_id=case_id, verdict=verdict, facts=_facts(board, rows), claims=claims,
                     contradictions=conflicts, settled=settled, gaps=gaps, cross_checks=rows, note=note)
