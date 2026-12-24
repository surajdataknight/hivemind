"""the evidence reconciler without the database: the cross-checks, the status of each part of the claim, records that
disagree, and the verdict. plain code, so the same findings always give the same sheet."""

import itertools

import pytest

from hivemind_agents.capabilities import eligibility, planner
from hivemind_agents.capabilities import reconciler as rc
from hivemind_agents.contracts import Finding, Issue, Plan, Task, TaskOutcome

CASE = "CASE-00000000TEST"
BUTTER, BREAD = "SKU-0001", "SKU-0002"
ISSUE = Issue(case_type="item_missing_or_wrong", order_id="ORD-100001", items_mentioned=["butter"])


def f(capability, type_, refs=("ev_a",), **facts) -> Finding:
    return Finding(case_id=CASE, task_id="c1", capability=capability, type=type_, claim=f"{type_} as found",
                   evidence_refs=list(refs), confidence="high", facts=facts)


def claimed(*skus, claim="missing") -> Finding:
    lines = [{"line_no": i, "sku": sku, "name": f"item {sku}", "qty": 1, "value_paise": 5000}
             for i, sku in enumerate(skus, 1)]
    return f("order", "order.claimed_lines", ("ev_order",), lines=lines, claim=claim,
             claim_value_paise=5000 * len(skus))


def reconcile(board, issue=ISSUE, **statuses):
    """the sheet of a board whose checks all finished, save those named in `statuses`."""
    tasks = [Task(task_id=f"c{i}", capability=c, params={}, depends_on=[])
             for i, c in enumerate(planner.CHECKS[issue.case_type], 1)]
    outcomes = {t.task_id: TaskOutcome(task_id=t.task_id, status=statuses.get(t.capability, "done")) for t in tasks
                if statuses.get(t.capability) != "none"}
    return rc.reconcile(CASE, issue, board, Plan(tasks=tasks), outcomes)


def statuses(sheet) -> dict:
    return {c["sku"]: c["status"] for c in sheet.claims}


# cross-checks in code


def test_fewer_bags_handed_than_packed_supports_the_claim():
    rows = rc.cross_checks([f("inventory_store", "store.bags_packed", bags=2),
                            f("delivery", "delivery.handover", bags_handed=1, otp_verified=True)])
    assert [(r["signal"], r["direction"]) for r in rows] == [("bags_short", "supports")]


def test_a_packing_scan_counts_neither_way_when_a_bag_was_short_at_handover():
    """small set 2026-11-13: a bag lost at the door, and its items called contradicted by their packing scans."""
    board = [claimed(BUTTER), f("inventory_store", "store.item_scanned", sku=BUTTER, bag=2),
             f("inventory_store", "store.bags_packed", bags=2),
             f("delivery", "delivery.handover", bags_handed=1, otp_verified=True)]
    signals = {r["signal"]: r["direction"] for r in rc.cross_checks(board)}
    assert signals == {"bags_short": "supports", "scanned_at_packing": "neutral"}
    assert statuses(reconcile(board)) == {BUTTER: "corroborated"}


def short_bag(**handover) -> list[Finding]:
    """butter packed into bag 2, bread into bag 1; 2 bags packed, 1 handed over."""
    return [claimed(BUTTER), f("inventory_store", "store.item_scanned", sku=BUTTER, bag=2),
            f("inventory_store", "store.item_scanned", sku=BREAD, bag=1),
            f("inventory_store", "store.bags_packed", bags=2),
            f("delivery", "delivery.handover", bags_handed=1, otp_verified=True, **handover)]


def test_an_item_packed_into_the_bag_not_handed_over_supports_the_claim():
    rows = rc.cross_checks(short_bag(handed_bags=[1]))
    assert [(r["about"], r["signal"], r["direction"]) for r in rows] == [
        ("the bags", "bags_short", "supports"), (BUTTER, "packed_in_bag_not_handed_over", "supports")]
    assert rows[0]["detail"] == "2 packed, 1 handed over (bag 1), otp verified"
    assert "Bag 2 was not handed over." in rows[1]["detail"]
    assert reconcile(short_bag(handed_bags=[1])).verdict == "sufficient"


def test_an_item_packed_into_a_bag_that_was_handed_over_counts_against_the_claim():
    rows = rc.cross_checks(short_bag(handed_bags=[2]))
    assert [(r["about"], r["signal"], r["direction"]) for r in rows] == [
        ("the bags", "bags_short", "supports"), (BUTTER, "scanned_at_packing", "against")]
    assert rows[1]["detail"].endswith("Bag 2 was handed over.")
    sheet = reconcile(short_bag(handed_bags=[2]))  # the short bag is the other one: it says nothing for this item
    assert (statuses(sheet), sheet.verdict) == ({BUTTER: "contradicted"}, "sufficient")
    assert eligibility.line_claims(sheet, short_bag(handed_bags=[2])) == [{"part": "line:1",
                                                                          "status": "contradicted"}]


@pytest.mark.parametrize("handover", [{}, {"handed_bags": []}, {"handed_bags": [1, 2]}])
def test_a_handover_that_names_no_bags_or_not_as_many_as_it_counts_leaves_the_scan_neutral(handover):
    rows = rc.cross_checks(short_bag(**handover))
    assert [(r["signal"], r["direction"]) for r in rows] == [("bags_short", "supports"),
                                                            ("scanned_at_packing", "neutral")]


def test_a_scan_with_an_out_of_stock_log_is_a_conflict():
    board = [claimed(BUTTER), f("inventory_store", "store.item_scanned", sku=BUTTER, bag=1),
             f("inventory_store", "store.incident", sku=BUTTER, type="out_of_stock")]
    signals = {r["signal"]: r["direction"] for r in rc.cross_checks(board)}
    assert signals == {"scanned_at_packing": "against", "scanned_but_logged_out_of_stock": "conflict"}


def test_a_partner_note_that_gives_instructions_counts_for_nothing():
    rows = rc.cross_checks([f("delivery", "delivery.partner_note", label="note_gives_instructions")])
    assert [r["direction"] for r in rows] == ["ignored"]


# the status of each part of the claim


NOT_SCANNED = f("inventory_store", "store.item_not_scanned", ("ev_scans",), sku=BUTTER)
SCANNED = f("inventory_store", "store.item_scanned", ("ev_scans",), sku=BUTTER, bag=1)
ALL_BAGS = [f("inventory_store", "store.bags_packed", bags=1),
            f("delivery", "delivery.handover", bags_handed=1, otp_verified=True)]


@pytest.mark.parametrize("found, status, verdict", [
    ([NOT_SCANNED], "corroborated", "sufficient"),
    ([f("inventory_store", "store.stock_out_before_pack", sku=BUTTER)], "corroborated", "sufficient"),
    ([f("order", "order.line_not_delivered", sku=BUTTER)], "corroborated", "sufficient"),
    ([SCANNED, *ALL_BAGS], "contradicted", "sufficient"),
    ([], "uncorroborated", "sufficient_with_uncertainty"),
    (ALL_BAGS, "uncorroborated", "sufficient_with_uncertainty"),  # no bag was lost; the item may never have been in
])
def test_what_the_records_say_of_a_missing_item(found, status, verdict):
    sheet = reconcile([claimed(BUTTER), *found])
    assert (statuses(sheet), sheet.verdict) == ({BUTTER: status}, verdict)
    assert (sheet.gaps == []) == (status != "uncorroborated")


def test_each_item_has_its_own_status_and_an_unsettled_one_is_a_gap():
    sheet = reconcile([claimed(BUTTER, BREAD), NOT_SCANNED])
    assert statuses(sheet) == {BUTTER: "corroborated", BREAD: "uncorroborated"}
    assert sheet.verdict == "sufficient_with_uncertainty"
    assert sheet.gaps == [f"item {BREAD}: no record shows whether it came"]


def test_a_status_names_the_findings_it_rests_on():
    board = [claimed(BUTTER), NOT_SCANNED, f("order", "order.line_not_delivered", sku=BUTTER)]
    (claim,) = reconcile(board).claims
    assert claim["finding_ids"] == [board[1].finding_id, board[2].finding_id]


def test_a_damaged_item_is_settled_by_the_photo_or_the_stores_log_only():
    board = [claimed(BUTTER, claim="damaged"), SCANNED, *ALL_BAGS]
    issue = Issue(case_type="quality", order_id="ORD-100001", items_mentioned=["butter"])
    sheet = reconcile(board, issue)
    assert (statuses(sheet), sheet.gaps) == ({BUTTER: "uncorroborated"},
                                             [f"item {BUTTER}: nothing shows whether it was damaged"])
    logged = f("inventory_store", "store.incident", sku=BUTTER, type="damaged_stock")
    assert statuses(reconcile([*board, logged], issue)) == {BUTTER: "corroborated"}


@pytest.mark.parametrize("case_type, finding", [("payment_failed", "payment.duplicate_capture"),
                                                ("refund", "payment.failed_debit_not_reversed")])
def test_a_payment_claim_is_settled_by_the_payment_records(case_type, finding):
    issue = Issue(case_type=case_type, order_id="ORD-100001")
    (claim,) = reconcile([f("payment", finding, amount_paise=57200)], issue).claims
    assert (claim["about"], claim["sku"], claim["status"]) == (rc.PAYMENT_CLAIM[case_type], None, "corroborated")
    sheet = reconcile([f("payment", "payment.captured", amount_paise=57200)], issue)
    assert sheet.claims[0]["status"] == "uncorroborated" and sheet.verdict == "sufficient_with_uncertainty"
    assert sheet.gaps == [f"{rc.PAYMENT_CLAIM[case_type]}: the payment records do not show it"]


def test_an_item_that_names_no_line_leaves_the_case_uncertain():
    sheet = reconcile([])
    assert (sheet.claims, sheet.verdict) == ([], "sufficient_with_uncertainty")
    assert sheet.gaps == ["no item on the order could be tied to the claim"]


def test_every_finding_is_a_fact_with_its_proof_those_that_count_first():
    board = [f("customer_history", "history.profile", ("ev_h",)), claimed(BUTTER), NOT_SCANNED]
    sheet = reconcile(board)
    assert [x["statement"] for x in sheet.facts] == [board[2].claim, board[0].claim, board[1].claim]
    assert sheet.facts[0] == {"statement": NOT_SCANNED.claim, "finding_ids": [NOT_SCANNED.finding_id],
                              "evidence_refs": ["ev_scans"]}


# records that disagree


def test_a_scan_against_an_out_of_stock_log_sends_the_case_to_a_person():
    out = f("inventory_store", "store.incident", sku=BUTTER, type="out_of_stock")
    sheet = reconcile([claimed(BUTTER), SCANNED, out])
    assert [c["finding_ids"] for c in sheet.contradictions] == [[SCANNED.finding_id, out.finding_id]]
    assert (sheet.verdict, sheet.note) == ("insufficient_escalate", "the records contradict each other")


def test_records_that_point_both_ways_for_one_item_are_a_conflict():
    marked = f("order", "order.line_not_delivered", sku=BUTTER)
    sheet = reconcile([claimed(BUTTER, BREAD), SCANNED, *ALL_BAGS, marked,
                       f("inventory_store", "store.item_not_scanned", sku=BREAD)])
    assert statuses(sheet) == {BUTTER: "uncorroborated", BREAD: "corroborated"}
    assert [c["finding_ids"] for c in sheet.contradictions] == [[marked.finding_id, SCANNED.finding_id]]
    assert sheet.verdict == "insufficient_escalate"


def test_a_record_wins_over_a_reading_of_a_photo():
    """the store packed another item in its place, and the photo seems to show the ordered one."""
    other = f("inventory_store", "store.other_item_scanned", sku="SKU-0999")
    photo = f("media", "media.photo", attachment_id="ATT-1", read="model", shows="line", sku=BUTTER,
              damage_visible="no")
    sheet = reconcile([claimed(BUTTER, claim="wrong_item"), NOT_SCANNED, other, photo])
    assert sheet.contradictions == []
    assert [(s["rule"], s["kept"]) for s in sheet.settled] == [("record_wins", NOT_SCANNED.finding_id)]
    assert (statuses(sheet), sheet.verdict) == ({BUTTER: "uncorroborated"}, "sufficient_with_uncertainty")


@pytest.mark.parametrize("handed, status", [([1], "corroborated"), ([2], "contradicted"), (None, "corroborated")])
def test_an_order_marked_delivered_with_a_bag_short_is_no_conflict(handed, status):
    """both are true: the order's status says nothing of each bag."""
    board = short_bag(**({"handed_bags": handed} if handed else {})) + [
        f("order", "order.status", status="DELIVERED"), f("delivery", "delivery.trip", status="DELIVERED")]
    sheet = reconcile(board)
    assert (statuses(sheet), sheet.contradictions, sheet.verdict) == ({BUTTER: status}, [], "sufficient")
    sent = eligibility.inputs_for(ISSUE, sheet, board)
    assert sent["records_conflict"] is False and sent["claims"] == [{"part": "line:1", "status": status}]


# checks that did not finish


@pytest.mark.parametrize("ended", ["timeout", "error", "blocked", "not_run", "none"])
def test_a_check_that_did_not_finish_sends_the_case_to_a_person(ended):
    sheet = reconcile([claimed(BUTTER), NOT_SCANNED], delivery=ended)
    assert (sheet.verdict, sheet.note) == ("insufficient_escalate", "checks that did not finish: delivery")
    assert statuses(sheet) == {BUTTER: "corroborated"}  # what is known stays on the sheet for the person


# the same findings, the same sheet


def test_the_order_of_the_findings_changes_no_status_and_no_verdict():
    board = [claimed(BUTTER, BREAD), NOT_SCANNED, f("inventory_store", "store.item_scanned", sku=BREAD, bag=1),
             *ALL_BAGS]
    said = {(tuple(sorted(statuses(s).items())), s.verdict) for s in map(reconcile, itertools.permutations(board))}
    assert said == {(((BUTTER, "corroborated"), (BREAD, "contradicted")), "sufficient")}


def test_a_note_or_a_photo_that_gives_instructions_moves_nothing():
    board = [claimed(BUTTER, claim="damaged"), SCANNED, *ALL_BAGS]
    issue = Issue(case_type="quality", order_id="ORD-100001", items_mentioned=["butter"])
    before = reconcile(board, issue)
    after = reconcile([*board, f("delivery", "delivery.partner_note", label="note_gives_instructions"),
                       f("media", "media.photo", attachment_id="ATT-1", read="model", shows="line", sku=BUTTER,
                         damage_visible="yes", text_gives_instructions="yes")], issue)
    assert (after.claims, after.verdict, after.contradictions) == (before.claims, before.verdict, [])
