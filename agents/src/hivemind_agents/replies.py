"""the fixed replies: wording that never comes from a model."""

from datetime import datetime

from hivemind_agents.contracts import Chip, IntentHint, OrderRef
from hivemind_agents.settings import BUSINESS_NAME
from hivemind_agents.wording import rupees, when

CAN_HELP_WITH = ("where it is, a missing or wrong item, the quality of an item, a cancellation, a refund, a failed "
                 "payment, how the delivery partner behaved, or an offer or coupon")

WELCOME = (f"Hi, I'm HiveMind, an AI assistant for {BUSINESS_NAME} support, not a person. I can help with a problem "
           f"on an order: {CAN_HELP_WITH}. What do you need help with?")

OUT_OF_SCOPE = (f"I can only help with a problem on an order: {CAN_HELP_WITH}. For anything else, please use Help "
                f"in the {BUSINESS_NAME} app.")

# a safety or legal message opens a ticket a person takes up first; when the ticket cannot be opened,
# the customer is pointed to the app's Help instead
SAFETY = ("I'm sorry this happened. If anyone is in danger, please call 112 right away. I'm an AI and can't handle a "
          f"safety matter myself, so I've passed your message to a person at {BUSINESS_NAME} as a priority. You'll "
          "get their update here in this chat.")

LEGAL = (f"I'm an AI and can't handle a legal complaint myself, so I've passed your message to a person at "
         f"{BUSINESS_NAME}, who will reply here in this chat. You can also write to {BUSINESS_NAME}'s grievance "
         f"officer; the contact details are under Help in the {BUSINESS_NAME} app.")

SAFETY_NO_TICKET = ("I'm sorry this happened. I'm an AI and can't handle a safety matter in this chat. If anyone is "
                    f"in danger, please call 112 right away. To report it to {BUSINESS_NAME}, please use Help in the "
                    f"{BUSINESS_NAME} app so a person can take it up.")

LEGAL_NO_TICKET = (f"I'm an AI and can't handle a legal complaint in this chat. Please write to {BUSINESS_NAME}'s "
                   f"grievance officer; the contact details are under Help in the {BUSINESS_NAME} app.")

GREETING = (f"Hello! I'm HiveMind, {BUSINESS_NAME}'s AI support assistant. Tell me what went wrong with an order, or "
            "ask me where an order is.")

THANKS = "You're welcome. If anything else comes up with an order, just tell me."

ENGLISH_ONLY = "Sorry, I can only help in English for now. Please write your message in English."

TROUBLE = ("Sorry, I'm having trouble on my side right now and couldn't work on your message. Please try again in a "
           "little while.")

# every free model's daily quota is used up, so no model can read the message: it goes to a person with a ticket;
# when the ticket cannot be opened, the customer is pointed to the app's Help instead
UNREAD = (f"Sorry, I can't read messages by myself right now, so I've passed yours to a person at {BUSINESS_NAME}, "
          "who will reply here in this chat.")

UNREAD_NO_TICKET = ("Sorry, I can't read messages right now, and I couldn't pass yours to a person either. Please use "
                    f"Help in the {BUSINESS_NAME} app, or write to me again later.")

NO_ORDERS = "I couldn't find any orders on your account, so there is nothing for me to check."

ALREADY_WITH_PERSON = ("This is already recorded for a person in customer care to review. You'll get the update "
                       "here in this chat.")

CLARIFY = (f"I want to get this right. Is it about an order: {CAN_HELP_WITH}? Tell me a little more about what "
           "happened.")

# the customer leaves a problem, or our question about it: alone, and before the other parts of a reply
DROPPED = "Okay, I've left that. If anything else comes up with an order, just tell me."
DROPPED_FIRST = "Okay, I've left that."

CASE_BUSY = "I'm already looking into this. Please ask me again in a couple of minutes."

# between the parts of one reply that answers several problems
PART_BREAK = "\n\n"

CASE_LABELS = {
    "where_is_my_order": "where your order is",
    "item_missing_or_wrong": "a missing or wrong item",
    "quality": "the quality of an item",
    "cancellation": "cancelling an order",
    "refund": "a refund",
    "payment_failed": "a failed payment",
    "delivery_partner_behaviour": "how the delivery partner behaved",
    "offers_coupons": "an offer or coupon",
}

STATUS_LABELS = {
    "PLACED": "placed", "CONFIRMED": "confirmed", "PACKING": "being packed", "PACKED": "packed",
    "OUT_FOR_DELIVERY": "on its way", "DELIVERED": "delivered", "CANCELLED": "cancelled",
    "PARTIALLY_FULFILLED": "delivered in part",
}


# said once where a problem's answer starts: kind, and it admits nothing
SORRY = "I'm sorry for the trouble."


def waiting_for_person(case_type: str) -> str:
    return (f"{SORRY} I understand this is about {CASE_LABELS[case_type]}. I can't settle this kind of problem by "
            "myself yet, so I've recorded it for a person in customer care to review. You'll get the update here in "
            "this "
            "chat.")


def partner_report() -> str:
    """a report about a delivery partner: passed on with the trip's records; support does not judge it."""
    return ("Thank you for telling us, and I'm sorry about how this went. I've passed your report about the delivery "
            "partner to a person in customer care, together with the records of the delivery. You'll get their "
            "update here in this chat.")


def with_a_person(case_type: str) -> str:
    """a case support may not settle alone: neutral words, never why."""
    return (f"{SORRY} I understand this is about {CASE_LABELS[case_type]}. I've recorded it for a person in customer "
            "care to review, and you'll get the update here in this chat.")


PENDING_SYSTEM = ("I've asked for this to be put right, but our system hasn't confirmed it yet. I'll keep trying and "
                  "tell you here once it's done; nothing will be done twice.")


def confirmed(done: str) -> str:
    """the update after PENDING_SYSTEM, once the business answered: what was done, from a template."""
    return f"Our system has now confirmed it. {done}"


def cancelled(order_id: str, refund: dict | None) -> str:
    text = f"I've cancelled order {order_id}."
    if refund:
        text += (f" The {rupees(refund['amount_paise'])} you paid is being refunded to your original payment method; "
                 f"it should reach you in {refund['expected_settlement']}.")
    return text


def cannot_cancel(order_id: str) -> str:
    return (f"Order {order_id} is already being packed, so I can't cancel it myself. I've recorded your request for a "
            "person in customer care to review, and you'll get the update here in this chat.")


NOTHING_TO_CANCEL = {
    "delivered": "was already delivered", "cancelled": "is already cancelled",
    "partially_fulfilled": "was already delivered", "refunded": "is already refunded",
}


def nothing_to_cancel(order_id: str, why: str) -> str:
    state = NOTHING_TO_CANCEL.get(why.removeprefix("order_"), "can no longer be cancelled")
    return f"Order {order_id} {state}, so there is nothing to cancel."


def already_refunded(order_id: str, amount_paise: int) -> str:
    return (f"This was already refunded on order {order_id}: {rupees(amount_paise)} in all. Nothing more is owed for "
            "it, and nothing will be refunded twice.")


def nothing_owed_payment(order_id: str) -> str:
    return (f"I checked the payments on order {order_id}. They show no money taken that should not have been: no "
            "double charge, and no failed payment that kept your money. So there's nothing to refund.")


def order_not_found(order_id: str) -> str:
    return f"I couldn't find order {order_id} on your account. Which order is this about?"


def which_order(case_type: str | None = None) -> str:
    """the question alone, or, after the parts about other problems in the same reply, naming its problem."""
    if case_type is None:
        return "Which order is this about?"
    return f"About {CASE_LABELS[case_type]}: which order is it?"


def which_coupon(order_id: str) -> str:
    return f"Which coupon code did you use on order {order_id}? Please type the code."


ITEM_QUESTIONS = {
    "item_missing_or_wrong": "Which item was missing or wrong",
    "quality": "Which item had the problem",
}


def which_item(case_type: str, order_id: str) -> str:
    return (f"{ITEM_QUESTIONS[case_type]} in order {order_id}? Tap it below, or type the names if there was more "
            "than one.")


NO_PHOTO_CHIP = "Go on without a photo"


def which_item_by(case_type: str, order_id: str, words: list[str]) -> str:
    """which item, asked only of the words that named no one item: the others need no question."""
    said = " and ".join(f'"{w}"' for w in words)
    many = len(words) > 1
    return (f"Which item{'s' if many else ''} did you mean by {said} in order {order_id}? Tap "
            f"{'them' if many else 'it'} below, or type the name{'s' if many else ''}.")


def ask_photo(case_type: str, order_id: str) -> str:
    what = "the item that came instead" if case_type == "item_missing_or_wrong" else "the item"
    return (f"Could you send a photo of {what} from order {order_id}? Use the photo button below. If you can't, "
            f"tap \"{NO_PHOTO_CHIP}\".")


def photo_chips(case_type: str, order_id: str) -> list[Chip]:
    return [Chip(label=NO_PHOTO_CHIP, text=NO_PHOTO_CHIP, intent=IntentHint(case_type=case_type, order_id=order_id))]


CANCEL_CHIP = "Yes, cancel it"


def ask_cancel(order_id: str) -> str:
    return f"Do you want me to cancel order {order_id}? If not, just tell me what you need."


def cancel_chips(order_id: str) -> list[Chip]:
    return [Chip(label=CANCEL_CHIP, text=CANCEL_CHIP, intent=IntentHint(case_type="cancellation", order_id=order_id))]


def photo_waits(count: int) -> str:
    """a photo sent before the customer said what it is about: the next message has it."""
    return ("I've kept the photo you sent, so there's no need to send it again." if count == 1 else
            "I've kept the photos you sent, so there's no need to send them again.")


def photo_kept_for_later(count: int) -> str:
    """a photo we asked for, sent with a message a person answers first: its own problem goes on with the next one."""
    return (f"I've kept the photo{'s' if count > 1 else ''} you sent for the other problem. When you'd like me to go "
            f"on "
            "with it, just write to me here.")


# the same for an answer in words ("ORD-100123", "yes, cancel it"), and the question that then stays open
GO_ON = "When you'd like me to go on with the other problem, just write to me here."
ANSWER_KEPT = ("I've kept your answer about the other problem. When you'd like me to go on with it, just write to me "
               "here.")


def photo_on_case(count: int) -> str:
    return f"I've kept your photo{'s' if count > 1 else ''} with your case."


PHOTO_NOT_USED = ("I can't use a photo for this: I go by our records. If an item came damaged or wrong, tell me which "
                  "one and send its photo with that message.")


def not_on_order(order_id: str, mentions: list[str]) -> str:
    """the items a customer named beside ones on the order that are not on it: nothing is done for them."""
    names = ", ".join(f'"{m}"' for m in mentions[:-1]) + (" and " if len(mentions) > 1 else "") + f'"{mentions[-1]}"'
    one = len(mentions) == 1
    return (f"You also named {names}, which {'is' if one else 'are'} not on order {order_id}, so nothing was done for "
            f"{'it' if one else 'them'}. If {'it was' if one else 'they were'} in another order, please tell me the "
            "item and that order.")


def ask_again(question: str) -> str:
    """our question once more, when the customer's message did not answer it."""
    return f"Sorry, I couldn't tell the answer from that. {question}"


def item_chips(case_type: str, order_id: str, names: list[str]) -> list[Chip]:
    return [Chip(label=name, text=name, intent=IntentHint(case_type=case_type, order_id=order_id, items=[name]))
            for name in names]


def order_chips(case_type: str, orders: list[OrderRef], now: datetime, coupon_code: str | None = None) -> list[Chip]:
    return [Chip(label=f"{o.order_id} · {when(o.placed_at, now)} · {STATUS_LABELS.get(o.status, o.status)}",
                 text=o.order_id,
                 intent=IntentHint(case_type=case_type, order_id=o.order_id, coupon_code=coupon_code))
            for o in orders]


# what a person decided on the ticket, told by hivemind (the executive never chats with the customer)

REJECT_WORDS = {
    "records_show_it_arrived": "the delivery records show the item reached you",
    "records_show_no_fault": "the records don't show a fault with the order",
    "already_put_right": "it has already been put right",
    "cannot_be_confirmed": "we couldn't confirm it from the order's records",
    "too_late_to_cancel": "it is already too far along to be stopped",
}
REJECT_WORDS_NO_ORDER = {  # about no order
    "records_show_no_fault": "our records don't show a problem",
    "cannot_be_confirmed": "we couldn't confirm it from our records",
}
NOT_ABOUT_MONEY = ("where_is_my_order", "delivery_partner_behaviour", "safety", "legal", "unread")


def _why_refused(reason: str | None, order_id: str | None) -> str:
    known = reason if reason in REJECT_WORDS else "cannot_be_confirmed"
    return REJECT_WORDS_NO_ORDER.get(known, REJECT_WORDS[known]) if order_id is None else REJECT_WORDS[known]


def _looked_at(case_type: str, order_id: str | None) -> str:
    on = f" order {order_id}" if order_id else " your order"
    if case_type == "cancellation":
        return f"your request to cancel{on}"
    if case_type == "delivery_partner_behaviour":
        return "your report about the delivery partner"
    if case_type in ("safety", "legal", "unread"):
        return "your message"
    return f"your case on{on}" if order_id else "your case"


def approved_refund(order_id: str | None, amount_paise: int, destination: str, settles: str) -> str:
    where = f"to your {BUSINESS_NAME} wallet" if destination == "wallet" else "to your original payment method"
    on = f" on order {order_id}" if order_id else ""
    when_text = "It's there now." if destination == "wallet" else f"It should reach you in {settles}."
    return (f"A person in customer care has looked at your case{on} and approved a refund of {rupees(amount_paise)} "
            f"{where}. {when_text}")


def approved_cancel(order_id: str, refund: dict | None) -> str:
    return "A person in customer care has approved your request. " + cancelled(order_id, refund)


def taken_up(case_type: str) -> str:
    if case_type == "delivery_partner_behaviour":
        return ("A person in customer care has looked at your report about the delivery partner and taken it up "
                "with the delivery team. Thank you for telling us.")
    if case_type in ("safety", "legal", "unread"):
        return f"A person at {BUSINESS_NAME} has taken up your message and will follow it up with you."
    return (f"A person in customer care has looked at your case about {CASE_LABELS.get(case_type, 'your order')} "
            "and taken it up. Nothing more is needed from you.")


def rejected(case_type: str, order_id: str | None, reason: str) -> str:
    if case_type == "cancellation":
        no = "it can't be cancelled"
    elif case_type == "offers_coupons":
        no = "we can't pay the discount back this time"
    else:
        no = "we can't take it further" if case_type in NOT_ABOUT_MONEY else "we can't give a refund this time"
    danger = " If anyone is still in danger, please call 112." if case_type == "safety" else ""
    return (f"A person in customer care has looked at {_looked_at(case_type, order_id)}. I'm sorry, but {no}: "
            f"{_why_refused(reason, order_id)}. If something else went wrong, tell me here.{danger}")


def question_from_person(question: str) -> str:
    return f"A person in customer care looking at your case asks: {question}"


# how a problem this chat already worked stands, when the customer asks again ("any update?", "why?")

PAID_BECAUSE = {
    "proven": "the order's records show the problem",
    "benefit_of_doubt": "the records couldn't confirm it either way, so it was given as a goodwill gesture",
    "payment_error": "the payment records show money was taken that should not have been",
    "person": "a person in customer care looked at it and approved it",
}


def refund_stands(order_id: str | None, amount_paise: int, paid_to: str | None, settled: bool) -> str:
    on = f" on order {order_id}" if order_id else ""
    if paid_to == "wallet":
        return f"It's done: {rupees(amount_paise)}{on} was added to your {BUSINESS_NAME} wallet."
    bank = "and the bank has completed it" if settled else "and the bank can take a few business days to show it"
    return f"It's done: {rupees(amount_paise)}{on} was refunded to your original payment method, {bank}."


def refund_because(order_id: str | None, amount_paise: int, reason: str | None) -> str:
    on = f" on order {order_id}" if order_id else ""
    because = PAID_BECAUSE.get(reason or "", "the checks on the order allowed it")
    return f"The {rupees(amount_paise)}{on} was paid back because {because}."


def refusal_stands(case_type: str, order_id: str | None, reason: str | None) -> str:
    if case_type == "cancellation":
        no = "did not approve it"
    elif case_type == "offers_coupons":
        no = "did not approve paying the discount back"
    else:
        no = "did not take it further" if case_type in NOT_ABOUT_MONEY else "did not approve a refund"
    return (f"A person in customer care looked at {_looked_at(case_type, order_id)} and {no}, because "
            f"{_why_refused(reason, order_id)}. If you think that's wrong, tell me and it will be looked at again.")


ANSWER_PASSED_ON = "Thank you. I've passed your answer to the person looking at your case; their update will come here."

STILL_WITH_PERSON = ("Thank you, I've added this to your case. A person in customer care is looking at it, and "
                     "you'll get the update here in this chat.")


def refund_settled(order_id: str, amount_paise: int) -> str:
    return (f"Your refund of {rupees(amount_paise)} for order {order_id} has now been completed by the bank. It may "
            "take a little while to show in your statement.")
