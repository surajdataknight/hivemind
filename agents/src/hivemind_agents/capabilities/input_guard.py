"""c2 input guard & pii redactor, pattern part: finds personal data by its shape and replaces it with tokens.

the same value gets the same token for the whole chat (<PHONE_1>), so a model can still follow the text. the
vault that maps a token back to its value stays in postgres and is never put in a prompt.

no model looks for personal data: it would have to be sent the text it must not get. shapes with a checksum or
a fixed form (cards, aadhaar, pan, ifsc) are found anywhere; numbers that could be anything (bank accounts, birth
dates) only after the words that name them; names only after a cue ("i'm", "my name is"); addresses from a house or
floor number or a numbered street. the customer's own name and saved addresses, from the business's records, are
found wherever they are written.
"""

import re
from collections.abc import Iterable

from hivemind_agents.contracts import GuardResult

MAX_MESSAGE_CHARS = 2000

_TOKEN = re.compile(r"<([A-Z0-9_]+)_(\d+)>")
_TAG = re.compile(r"</?[A-Za-z][^<>]{0,200}>")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_CARD = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")
_UPI = re.compile(r"(?<![\w.\-])[A-Za-z0-9][A-Za-z0-9._\-]{1,255}@[A-Za-z]{2,64}(?![\w.\-@])")
_PHONE = re.compile(r"(?<![\w-])(?:\+?91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?![\w-])")
_CARD_LAST4 = re.compile(
    r"(?i)(?:\b(?:card|account|a/c)\b[^\n.]{0,30}?"
    r"\b(?:ending(?: in| with)?|ends (?:in|with)|last (?:4|four)(?: digits)?)"
    r"\s*(?:is|are|:)?\s*)(\d{4})\b|((?:[xX*]{4}[\s-]?){1,3}\d{4})\b")
_PINCODE = re.compile(r"(?i)\bpin\s*(?:code)?\s*(?:is|:|-)?\s*([1-9]\d{5})\b")

_AADHAAR = re.compile(r"(?<![\w-])([2-9]\d{3})[ -]?(\d{4})[ -]?(\d{4})(?![\w-])")
_AADHAAR_WORD = re.compile(r"(?i)\b(?:aadh?aa?r|uid|uidai)\b")
_PAN = re.compile(r"(?i)(?<![\w-])[a-z]{3}[abcfghljpt][a-z]\d{4}[a-z](?![\w-])")
_IFSC = re.compile(r"(?i)(?<![\w-])[a-z]{4}0[a-z0-9]{6}(?![\w-])")
_ACCOUNT = re.compile(r"(?i)\b(?:a/?c|acc|acct|account)\.?\s*(?:no\.?|number|num|#)?\s*(?:is|:|-)?\s*"
                      r"(\d[\d -]{7,20}\d)")
_BIRTH = re.compile(r"(?i)\b(?:born(?: on)?|dob|d\.o\.b\.?|date of birth|birthday|birth date)\s*(?:is|:|-|on)?\s*"
                    r"(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}|\d{1,2}(?:st|nd|rd|th)?\s+[a-z]{3,9},?\s+\d{4}"
                    r"|[a-z]{3,9}\s+\d{1,2},?\s+\d{4})")
# any six digits that look like a pincode, but not an order number or an amount
_ANY_PINCODE = re.compile(r"(?i)(?<![\w-])(?<!₹)(?<!₹ )(?<!rs\.)(?<!rs )(?<!rs\. )(?<!#)(?<!no\. )"
                          r"(?<!order )(?<!order no )(?<!order no\. )(?<!order number )(?<!order id )"
                          r"[1-8]\d{2}\s?\d{3}(?![\w-])(?!\s*(?:paise|rupees|rs\b|inr\b))")
_NUMBER_WORD = r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|double\s+\w+|triple\s+\w+)"
_SPELLED_PHONE = re.compile(rf"(?i)\b{_NUMBER_WORD}(?:[\s,-]+{_NUMBER_WORD}){{6,}}\b")
_SPELLED_EMAIL = re.compile(r"(?i)\b[\w.]+(?:\s+dot\s+\w+)*\s+(?:at|\[at\]|\(at\))\s+\w+(?:\s+dot\s+[a-z]{2,})+\b")
_HOUSE = re.compile(r"(?i)\b(?:flat|house|h\.?\s?no|door|plot|apartment|apt|room|villa|block|tower|wing)\b\.?"
                    r"\s*(?:no\.?|number|#)?\s*[-:]?\s*\w*\d\w*|#\s?\d{1,4}[a-z]?\b")
_STREET = re.compile(r"(?i)\b\d+\w*\s+(?:[a-z][\w.]*\s+){0,3}(?:cross|main|road|rd|street|st|lane|layout|nagar|"
                     r"sector|block|stage|phase|colony|apartments?|enclave|circle|avenue|marg|floor)\b")
_ADDRESS_PART = re.compile(r"(?i)\b(?:cross|main|road|street|lane|layout|nagar|sector|block|stage|phase|colony|"
                           r"apartments?|enclave|circle|avenue|marg|society|residency|towers?|heights|floor|"
                           r"bengaluru|bangalore|mumbai|delhi|chennai|hyderabad|pune|kolkata|gurgaon|noida)\b"
                           r"|\b[1-8]\d{5}\b")
_PLACE_NAME = re.compile(r"\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\s*$")
_NAME_CUE = re.compile(r"(?:\b(?:[Ii]'?m|[Ii] am|[Mm]y name is|[Nn]ame is|[Nn]ame:|[Nn]ame\s*-|[Nn]ame|[Tt]his is|"
                       r"[Rr]egards,?|[Tt]hanks,?)\s+)([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})(?![A-Za-z])")
# capitalised words that follow a cue without being a name
_NOT_NAMES = {
    "A", "About", "Again", "Also", "Always", "An", "Angry", "Annoyed", "Asking", "At", "Back", "Calling", "Charged",
    "Confused", "Disappointed", "Done", "English", "Expecting", "Facing", "Fed", "Fine", "Frustrated", "From",
    "Getting", "Glad", "Going", "Good", "Grateful", "Happy", "Having", "Hello", "Here", "Hey", "Hi", "HiveMart",
    "HiveMind", "Hoping", "Hungry", "In", "Just", "Looking", "Mad", "Missing", "Never", "Not", "Now", "Ok", "Okay",
    "On", "Order", "Ordered", "Please", "Really", "Refund", "Reporting", "Requesting", "Sad", "Shocked", "So",
    "Sorry", "Still", "Supposed", "Sure", "Talking", "Telling", "Thank", "Thankful", "Thanks", "The", "Tired",
    "Trying", "Unhappy", "Upset", "Very", "Waiting", "Writing", "Your",
}

Known = Iterable[tuple[str, str]]  # (kind, value): the customer's own details, from the business's records


def luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


_VERHOEFF_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
               [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
               [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
               [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_VERHOEFF_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
               [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
               [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]


def verhoeff_ok(digits: str) -> bool:
    """the checksum an aadhaar number carries in its last digit"""
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def known_details(me: dict) -> list[tuple[str, str]]:
    """what the guard hides wherever it is written: the customer's name, their first name alone, and the first line
    of each saved address"""
    name = (me.get("name") or "").strip()
    first = name.split()[0] if name else ""
    known = [("NAME", name)] + ([("NAME", first)] if len(first) >= 3 and first != name else [])
    return known + [("ADDRESS", a["line1"].strip()) for a in me.get("addresses") or [] if a.get("line1")]


def address_spans(text: str) -> list[tuple[int, int]]:
    """an address starts at a house or floor number or a numbered street, and runs on over the comma-separated
    pieces after it while they look like parts of an address"""
    spans = []
    for m in [*_HOUSE.finditer(text), *_STREET.finditer(text)]:
        end = m.end()
        while piece := re.match(r"\s*,\s*([^,.!?\n]{1,40})", text[end:]):
            if not (_ADDRESS_PART.search(piece.group(1)) or _PLACE_NAME.match(piece.group(1))):
                place = re.match(r"\s*,\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b", text[end:])  # "..., Indiranagar please"
                end += place.end() if place else 0
                break
            end += piece.end()
        spans.append((m.start(), end))
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


class PiiVault:
    """token <-> value for one chat. `new` holds what this run added, for the store to save."""

    def __init__(self, entries: dict[str, tuple[str, str]] | None = None):
        self.entries: dict[str, tuple[str, str]] = dict(entries or {})  # token -> (kind, value)
        self.new: dict[str, tuple[str, str]] = {}

    def token_for(self, kind: str, value: str) -> str:
        for token, (k, v) in self.entries.items():
            if k == kind and v == value:
                return token
        number = 1 + sum(1 for k, _ in self.entries.values() if k == kind)
        token = f"<{kind}_{number}>"
        self.entries[token] = (kind, value)
        self.new[token] = (kind, value)
        return token

    def restore(self, text: str) -> str:
        """tokens back to their values, for showing the customer their own words."""
        return _TOKEN.sub(lambda m: self.entries.get(m.group(0), ("", m.group(0)))[1], text)


def neutralise_markup(text: str) -> str:
    """drops control characters and tags; any angle bracket left becomes a look-alike, so a `<...>` in the
    cleaned text can only be one of our own tokens."""
    text = _CONTROL.sub("", text)
    text = _TAG.sub("", text)
    return text.replace("<", "‹").replace(">", "›")


def guard(text: str, vault: PiiVault, known: Known = ()) -> GuardResult:
    text = neutralise_markup(text)[:MAX_MESSAGE_CHARS]
    found: dict[str, int] = {}
    flags: list[str] = []

    def swap(kind: str, value: str) -> str:
        found[kind] = found.get(kind, 0) + 1
        return vault.token_for(kind, value)

    # the customer's own details first, longest first, so a name is not cut into its first name
    for kind, value in sorted({(k, v) for k, v in known if v}, key=lambda kv: -len(kv[1])):
        text = re.sub(rf"(?i)(?<!\w){re.escape(value)}(?!\w)", lambda m, k=kind: swap(k, m.group(0)), text)

    def card(match: re.Match) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if not 13 <= len(digits) <= 19 or not luhn_ok(digits):
            return match.group(0)
        if "contains_payment_credential" not in flags:
            flags.append("contains_payment_credential")
        return swap("CARD", match.group(0))

    def last4(match: re.Match) -> str:
        if match.group(1):  # "card ending 1234": keep the words, swap the digits
            return match.group(0)[: match.start(1) - match.start(0)] + swap("CARD_LAST4", match.group(1))
        return swap("CARD_LAST4", match.group(2))

    def pincode(match: re.Match) -> str:
        return match.group(0)[: match.start(1) - match.start(0)] + swap("PINCODE", match.group(1))

    # cards first: a card number holds runs of digits a phone pattern could take
    text = _CARD.sub(card, text)
    text = _EMAIL.sub(lambda m: swap("EMAIL", m.group(0)), text)
    text = _UPI.sub(lambda m: swap("UPI", m.group(0)), text)
    text = _PHONE.sub(lambda m: swap("PHONE", m.group(0)), text)
    text = _CARD_LAST4.sub(last4, text)
    text = _PINCODE.sub(pincode, text)

    def aadhaar(match: re.Match) -> str:
        near = _AADHAAR_WORD.search(text[max(0, match.start() - 40):match.end() + 20])
        return swap("AADHAAR", match.group(0)) if verhoeff_ok("".join(match.groups())) or near else match.group(0)

    def after_words(kind: str):  # keeps the words that named the value, swaps the value
        return lambda m: m.group(0)[: m.start(1) - m.start(0)] + swap(kind, m.group(1))

    def name(match: re.Match) -> str:
        words = match.group(1).split()
        while words and words[-1] in _NOT_NAMES:
            words.pop()
        if not words or words[0] in _NOT_NAMES:
            return match.group(0)
        value = " ".join(words)
        return match.group(0).replace(value, swap("NAME", value), 1)

    text = _AADHAAR.sub(aadhaar, text)
    text = _ACCOUNT.sub(after_words("BANK_ACCOUNT"), text)
    text = _PAN.sub(lambda m: swap("PAN", m.group(0)), text)
    text = _IFSC.sub(lambda m: swap("IFSC", m.group(0)), text)
    text = _BIRTH.sub(after_words("BIRTH_DATE"), text)
    text = _SPELLED_EMAIL.sub(lambda m: swap("EMAIL", m.group(0)), text)
    text = _SPELLED_PHONE.sub(lambda m: swap("PHONE", m.group(0)), text)
    for start, end in reversed(address_spans(text)):
        text = text[:start] + swap("ADDRESS", text[start:end]) + text[end:]
    text = _ANY_PINCODE.sub(lambda m: swap("PINCODE", m.group(0)), text)
    text = _NAME_CUE.sub(name, text)
    return GuardResult(sanitised_text=text.strip(), flags=flags, pii_found=found)
