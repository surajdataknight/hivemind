"""the live map's words for what a run recorded: kinds of problem, the checks' findings, the rules' reasons.

fixed words, filled with names, amounts and codes from the records. nothing here is written by a model.
"""

from typing import Any

from hivemind_agents.contracts import Finding
from hivemind_agents.wording import rupees

CASE = {  # each kind of problem, as it reads after "this is about"
    "where_is_my_order": "where an order is", "item_missing_or_wrong": "a missing or wrong item",
    "quality": "an item that came damaged", "cancellation": "cancelling an order", "refund": "getting money back",
    "payment_failed": "a payment that went wrong", "delivery_partner_behaviour": "how a delivery partner behaved",
    "offers_coupons": "a coupon",
}
CELL = {  # a check -> its cell on the map
    "order": "order", "payment": "payment", "inventory_store": "store", "delivery": "delivery", "media": "media",
    "customer_history": "history", "risk": "risk",
}
NAME = {"order": "Order", "payment": "Payment", "store": "Inventory & store", "delivery": "Delivery",
        "media": "Media analyst", "history": "Customer history", "risk": "Risk & fraud"}
ASKS = {  # the one question each check answers
    "order": "is it on the order, and what did it cost?", "payment": "what was paid, and is any of it back already?",
    "store": "was it packed?", "delivery": "did the bags arrive, and when?", "media": "what does the photo show?",
    "history": "any past claims?", "risk": "is it safe to settle this without a person?",
}
HIDDEN = {  # what the guard hides, one and many
    "NAME": ("name", "names"), "ADDRESS": ("address", "addresses"), "PHONE": ("phone number", "phone numbers"),
    "EMAIL": ("email address", "email addresses"), "CARD": ("card number", "card numbers"),
    "CVV": ("card security code", "card security codes"), "PINCODE": ("PIN code", "PIN codes"),
    "UPI": ("UPI id", "UPI ids"), "AADHAAR": ("Aadhaar number", "Aadhaar numbers"),
    "BANK_ACCOUNT": ("bank account number", "bank account numbers"), "PAN": ("PAN number", "PAN numbers"),
    "IFSC": ("bank branch code", "bank branch codes"), "BIRTH_DATE": ("date of birth", "dates of birth"),
    "NUMBER": ("long number", "long numbers"),
}
STATUS = {"PLACED": "placed", "CONFIRMED": "confirmed, not packed yet", "PACKING": "being packed",
          "PACKED": "packed, waiting for a delivery partner", "OUT_FOR_DELIVERY": "on its way",
          "DELIVERED": "delivered", "CANCELLED": "cancelled", "PARTIALLY_FULFILLED": "delivered in part"}
SIGNAL = {  # what each risk signal means here; the customer is never told
    "claim_velocity": "3 or more claims in 30 days", "high_claim_ratio": "claims on many of their orders",
    "high_claim_value_share": "the claim is most of the order's value",
    "new_account_high_value": "a new account with a large claim",
    "linked_accounts_with_claims": "shares a phone, address or UPI id with accounts that have claims",
    "linked_accounts": "shares a phone, address or UPI id with another account",
    "earlier_claim_rejected_by_person": "a person turned down an earlier claim",
}
RULE = {  # the rules' reason codes
    "records_show_it_missing": "the records show it never came",
    "records_show_it_damaged": "the photo or the store's records show the damage",
    "not_proven_small_claim_low_risk": "it can't be proven, but the claim is small and the risk is low",
    "risk_not_low": "it can't be proven, and goodwill is only for low-risk customers",
    "too_many_earlier_claims": "it can't be proven, and there are too many earlier claims for goodwill",
    "over_the_benefit_of_doubt_cap": "it can't be proven, and it is worth more than goodwill may cover",
    "over_the_daily_benefit_of_doubt_cap": "it can't be proven, and today's goodwill for this customer is used up",
    "records_in_conflict_or_unclear": "the records are unclear or disagree",
    "no_item_named": "no item on the order could be tied to the claim",
    "not_a_line_of_this_order": "the item is not on this order",
    "no_order_on_the_case": "there is no order to check it against",
    "no_rule_for_this_case_type": "no rule covers this kind of problem",
    "charged_twice": "the payment records show the same amount taken twice",
    "failed_payment_took_money": "a failed payment took money and never gave it back",
    "records_show_no_money_owed": "the payment records show no money owed",
    "records_do_not_show_it": "the payment records don't show it",
    "not_packed_yet": "the store has not started packing",
    "packing_started": "the store has already started packing",
    "order_delivered": "the order was already delivered", "order_cancelled": "the order was already cancelled",
    "order_partially_fulfilled": "the order was already delivered in part",
    "a_person_reviews_partner_reports": "a person always reads a report about a delivery partner",
    "status_answer_only": "it is a question, so there is nothing to pay",
    "over_the_case_limit": "it is over what HiveMind may pay on one case",
    "over_the_customer_daily_budget": "it is over what HiveMind may pay this customer in a day",
    "over_the_global_daily_budget": "it is over what HiveMind may pay out in a day",
}
COUPON_RULE = {"not_started": "the offer had not started yet", "expired": "the offer had ended",
               "first_order_only": "it is only for a first order", "min_cart": "the cart was under the offer's minimum",
               "delivery_already_free": "delivery was free already", "unknown_code": "there is no offer with this code"}
NUMBER = ("No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten")


def number(n: int) -> str:
    return NUMBER[n] if n < len(NUMBER) else str(n)


def many(n: int, one: str, more: str | None = None) -> str:
    return f"{n} {one if n == 1 else more or one + 's'}"


def listed(names: list[str]) -> str:
    names = list(dict.fromkeys(names))
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}" if names else ""


def first_up(text: str) -> str:
    return text[:1].upper() + text[1:]


def short(name: str) -> str:
    """an order line's name without its pack size."""
    return name.split("(")[0].strip()


def rule_reason(code: str) -> str:
    """a reason code of the rules in words; a code with a cap after it gives the cap (the reason it needs a person)."""
    code = code.split(";")[-1]
    if code.startswith("already_refunded"):
        return "it was already refunded"
    return RULE.get(code, code.replace("_", " "))


def route_reason(why: str) -> str:
    """one of the approval router's recorded reasons in words."""
    if why == "within the rules and the limits":
        return "the rules allow it, and it is under the limits"
    if why == "over the case limit":
        return RULE["over_the_case_limit"]
    if why.startswith("risk band "):
        band = why.removeprefix("risk band ")
        return "the risk check gave no answer" if band == "unknown" else f"the risk is {band}"
    if why.startswith("the customer's message tries to give the system orders"):
        return "the message tried to give HiveMind orders"
    if why.startswith("review: "):
        return {"review: risk band elevated": "the risk is raised",
                "review: the records disagreed": "the records disagreed",
                "review: several issues in one message": "the message holds more than one problem",
                "review: the customer disputes an earlier outcome": "the customer disagrees with an earlier outcome",
                }.get(why, why.removeprefix("review: "))
    for start, words in (("a delivery partner's note gives instructions",
                          "a delivery partner's note tried to give orders"),
                         ("a store incident note gives instructions", "a store note tried to give orders"),
                         ("a photo carries writing that gives instructions", "writing in a photo tried to give orders"),
                         ("a photo was sent with another claim before", "the same photo came with another claim"),
                         ("owed money and benefit of doubt", "part is owed and part is goodwill, which may only go to "
                                                             "the wallet, and the customer did not ask for the wallet"),
                         ("no one way to pay", "the parts can't all be paid the same way")):
        if why.startswith(start):
            return words
    part, _, code = why.partition(": ")
    if code and part.split(":")[0] in ("line", "order", "capture", "intent"):
        return rule_reason(code)
    return rule_reason(why) if " " not in why else why


def conflict(why: str) -> str:
    """why two records disagree: a sentence as it was recorded, or the name of the cross-check that saw it."""
    return {"scanned_but_logged_out_of_stock": "the scan says packed, but the store's log says it had run out"}.get(
        why, why.replace("_", " ") if " " not in why else why)


def finding_line(f: Finding, names: dict[str, str]) -> tuple[int, str] | None:
    """(how much it matters, its line on the case board); none for a finding another line already tells."""
    facts: dict[str, Any] = f.facts
    item = short(names.get(facts.get("sku") or "", "An item"))
    money = rupees(facts.get("amount_paise") or 0)
    match f.type:
        case "order.claimed_lines":
            lines = [short(line["name"]) for line in facts.get("lines", [])]
            return 5, f"{listed(lines)}: on the order"
        case "order.claim_not_on_order":
            return 6, f"{many(len(facts.get('mentions') or [1]), 'named item')} not on the order"
        case "order.line_not_delivered":
            return 9, f"{item}: marked {str(facts.get('status')).lower()}"
        case "order.status":
            return 1, f"Order {STATUS.get(facts.get('status', ''), 'found')}"
        case "payment.duplicate_capture":
            return 9, f"{rupees(facts.get('extra_paise') or 0)} taken twice"
        case "payment.failed_debit_not_reversed":
            return 9, f"A failed payment took {money}, not returned"
        case "payment.failed_debit_reversed":
            return 6, f"A failed payment of {money} came back"
        case "payment.failed_without_debit":
            return 4, "A failed payment took nothing"
        case "payment.refunds_made":
            return 8, f"{rupees(facts.get('total_paise') or 0)} already refunded"
        case "payment.captured":
            times = facts.get("captures") or 0
            return 3, "Paid once" if times == 1 else f"Paid in {times} payments" if times else "Nothing was paid"
        case "store.item_not_scanned":
            return 9, f"{item}: never scanned"
        case "store.item_scanned":
            return 7, f"{item}: scanned at packing"
        case "store.other_item_scanned":
            return 8, "An item not on the order was packed"
        case "store.stock_out_before_pack":
            return 8, f"{item}: had run out"
        case "store.bags_packed":
            return 4, f"{many(facts.get('bags') or 0, 'bag')} packed"
        case "store.incident":
            return 6, f"Store log: {str(facts.get('type')).replace('_', ' ')}"
        case "delivery.handover":
            code = "code matched" if facts.get("otp_verified") else "code not checked"
            return 6, f"{many(facts.get('bags_handed') or 0, 'bag')} handed over, {code}"
        case "delivery.late":
            return 5, f"{many(facts.get('late_by_min') or 0, 'minute')} late"
        case "delivery.partner_stopped":
            return 3, f"The partner stood still for {many(facts.get('minutes') or 0, 'minute')}"
        case "delivery.partner_note":
            label = str(facts.get("label"))
            said = {"unreadable": "could not be read", "none": "nothing about this",
                    "note_gives_instructions": "tries to give orders"}.get(label,
                                                                           label.removeprefix("note_").replace("_",
                                                                                                               " "))
            return (9 if label == "note_gives_instructions" else 4), f"Partner's note: {said}"
        case "media.photo":
            if facts.get("read") != "model":
                return 6, "Photo: could not be read"
            if facts.get("text_gives_instructions") == "yes":
                return 9, "Writing in the photo tries to give orders"
            if facts.get("shows") == "line":
                seen = facts.get("damage_visible") or ""
                damage = {"yes": "damage seen", "no": "no damage seen"}.get(seen, "can't tell")
                return 8, f"Photo: {item}, {damage}"
            return 7, "Photo: " + ("an item not on the order" if facts.get("shows") == "another_product" else "can't "
                                                                                                              "tell")
        case "media.photo_reused":
            return 9, "The photo came with another claim"
        case "history.profile":
            claims = facts.get("claims") or 0
            return 5, f"{many(claims, 'earlier claim')} in 180 days" if claims else "No claims in 180 days"
        case "risk.assessment":
            return 10, f"Risk is {'raised' if facts.get('band') == 'elevated' else facts.get('band')}"
    return None  # the trip itself and missing gps points: the lines above tell what matters of them
