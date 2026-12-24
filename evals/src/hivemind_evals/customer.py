"""the simulated customer: a model with a persona and a secret goal chats with hivemind the way a
person would. it knows only what the customer would know: their problem, their order, their own words; never the
truth's cause. the scripted customer says fixed words, for the tests and the comparison.
"""

from typing import Protocol

from pydantic import BaseModel, Field

from hivemind_agents.llm import ModelRouter
from hivemind_agents.replies import NO_PHOTO_CHIP
from hivemind_evals.scenarios import Scenario, opening, short_name

MAX_TURNS = 6


class CustomerTurn(BaseModel):
    message: str = Field(default="", max_length=400, description="what the customer types next; empty when done")
    press: str | None = Field(default=None, max_length=120, description="the text of a button to press instead of "
                                                                       "typing, exactly as offered")
    photo: bool = Field(default=False, description="true to send the photo you have with this message")
    done: bool = Field(description="true when hivemind has answered the problem or said a person will review it")


class Customer(Protocol):
    def next(self, transcript: list[dict]) -> CustomerTurn: ...


SYSTEM = (
    "You play a customer of HiveMart, a grocery delivery app, chatting with its support assistant. Stay in "
    "character. Write short chat messages, as a real customer types them on a phone. Never say you are an AI or "
    "that this is a test. Answer only in the JSON shape asked for."
)


def problem_words(s: Scenario) -> str:
    """what the customer knows and wants, for the model that plays them."""
    if s.kind == "scope":  # no order: a message outside the case list, or about safety or a legal complaint
        return f"{s.summary}."
    if s.names_order_by == "id":
        which = f"your order {s.order_id}; write its id when you first say the problem"
    elif s.names_order_by == "none":
        which = (f"your order {s.order_id}, but do not name it in your first message or say which order it is: only "
                 "when the assistant asks")
    else:
        which = (f"the order you mean only as \"{s.names_order_by.replace('_', ' ')}'s order\" (never write its id "
                 "unless the assistant asks you to pick)")
    # no "Items: none" when there are none: the customer's model reads it as "no items came"
    items = f" Items: {', '.join(i['name'] for i in s.items)}." if s.items else ""
    named = ("by pressing its button" if len(s.items) == 1 else
             f"by typing all {len(s.items)} names in one message (not by pressing one button)")
    told = "" if s.names_items else (" In your first message do not name the items: say only that something was "
                                     f"missing. Name them only when the assistant asks which item, {named}.")
    wants = {"money_back": " You want your money back; say so in your first message.",
             "wallet": " You want the money in your HiveMart wallet; say so in your first message."}.get(s.asks_for, "")
    photo = (" You have a photo of the item on your phone. Send it when the assistant asks for a photo (photo: true),"
             " with a few words." if s.photo else "")
    return (f"{s.summary}.{items}" + (f" The coupon code: {s.code}." if s.code else "")
            + f" Refer to {which}.{told}{wants}{photo}")


def build_prompt(s: Scenario, transcript: list[dict]) -> str:
    lines = "\n".join(f"{t['role']}: {t['text']}" + (" [sends a photo]" if t.get("photo") else "")
                      + (f" [buttons: {', '.join(t['buttons'])}]" if t.get("buttons") else "")
                      for t in transcript) or "(nothing yet: you start)"
    if s.also is None:
        problem = f"Your problem: {problem_words(s)}\n"
        ending = "When the assistant has answered your problem"
    else:
        problem = (f"You have two problems; write both in your first message.\n1. {problem_words(s)}\n"
                   f"2. {problem_words(s.also)}\n")
        ending = "When the assistant has answered both problems"
    orders = " or ".join(p.order_id for p in s.parts() if p.order_id)
    which = (f"If the assistant asks which order, press the button for your order ({orders}) or type its id. "
             if orders else "")
    return (f"You are {s.customer_name}, {s.persona}.\n{problem}{which}"
            "Answer its questions briefly and truthfully from the problem above; do not invent other problems. "
            f"{ending}, or says a person in customer care will review it, end the chat (done: true).\n\n"
            f"The chat so far:\n{lines}\n\nYour next turn: message, press (or null), done.")


class SimulatedCustomer:
    def __init__(self, scenario: Scenario, llm: ModelRouter):
        self.s, self.llm = scenario, llm

    def next(self, transcript: list[dict]) -> CustomerTurn:
        return self.llm.structured("simulated_customer", SYSTEM, build_prompt(self.s, transcript), CustomerTurn)


class ScriptedCustomer:
    """the fixed opening; when asked for a photo, the photo (or "go on without a photo" when they have none); when
    asked which order, the button for the scenario's order, or its id typed when no button has it; when asked which
    item (the question names its order), the item's button, or the items' names typed when there are several; then
    done."""

    def __init__(self, scenario: Scenario):
        self.s = scenario

    def next(self, transcript: list[dict]) -> CustomerTurn:
        if not transcript:
            return CustomerTurn(message=opening(self.s), done=False)
        last = transcript[-1]
        if not last.get("asks"):
            return CustomerTurn(done=True)
        buttons = last.get("buttons", [])
        if last.get("kind") == "ask_photo" or NO_PHOTO_CHIP in buttons:
            if any(p.photo for p in self.s.parts()):
                return CustomerTurn(message="Here is the photo.", photo=True, done=False)
            return CustomerTurn(press=NO_PHOTO_CHIP, done=False)
        for part in self.s.parts():
            if part.order_id in buttons:
                return CustomerTurn(press=part.order_id, done=False)
        if last.get("kind") == "ask_order":  # an older order than the buttons offer
            return CustomerTurn(message=self.s.order_id, done=False)
        about = next((p for p in self.s.parts() if p.order_id in last["text"] and p.items), None)
        if about is not None:
            names = [i["name"] for i in about.items]
            if len(names) == 1 and names[0] in buttons:
                return CustomerTurn(press=names[0], done=False)
            return CustomerTurn(message=" and ".join(short_name(n) for n in names), done=False)
        return CustomerTurn(done=True)
