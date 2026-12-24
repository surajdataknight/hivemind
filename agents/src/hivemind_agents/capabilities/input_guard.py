"""the input guard & pii redactor: finds personal data and replaces it with tokens.

the same value gets the same token for the whole chat (<PHONE_1>), so a model can still follow the text. the
vault that maps a token back to its value stays in postgres and is never put in a prompt.

no cloud model looks for personal data: it would have to be sent the text it must not get. the patterns: shapes
with a checksum or a fixed form (cards, aadhaar, pan, ifsc) are found anywhere; any other long number (9 digits or
more: a phone, an account, a payment reference) is hidden too, as no model needs one; dates only after the words that
name a birth date; names after a cue ("i'm", "my name is", "my wife", "Rahul here") or ending in a common surname;
addresses from a house or floor number, a numbered street, or a house number after "deliver to", "my address is".
the customer's own name and saved addresses, from the business's records, are found wherever they are written.
when the chat service has them, two local models find names and addresses too (pii_finder); what either the
patterns or the models find is hidden, except a find made only of words from the items and codes of the customer's
recent orders.
"""

import re
from collections.abc import Callable, Iterable

from hivemind_agents.backend_client import BackendError, NotFound
from hivemind_agents.capabilities.surnames import SURNAMES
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
_CVV = re.compile(r"(?i)\b(?:cvv2?|cvc2?|card verification(?: value| code)?|security code)\s*(?:no\.?|number|code)?\s*"
                  r"(?:is|:|-)?\s*(\d{3,4})(?!\d)")
_PINCODE = re.compile(r"(?i)\bpin\s*(?:code)?\s*(?:is|:|-)?\s*([1-9]\d{5})\b")

_AADHAAR = re.compile(r"(?<![\w-])(\d{4})[ -]?(\d{4})[ -]?(\d{4})(?![\w-])")
_AADHAAR_WORD = re.compile(r"(?i)\b(?:aa?dh?aa?r|uid|uidai|kyc)\b")
_PAN = re.compile(r"(?i)(?<![a-z0-9])[a-z]{3}[abcfghljpt][a-z]\d{4}[a-z](?![a-z0-9])")
_IFSC = re.compile(r"(?i)(?<![\w-])[a-z]{4}0[a-z0-9]{6}(?![\w-])")
_ACCOUNT = re.compile(r"(?i)\b(?:a/?c|acc|acct|account)\.?\s*(?:no\.?|number|num|#)?\s*(?:is|:|-)?\s*"
                      r"(\d[\d -]{7,20}\d)")
_BIRTH = re.compile(r"(?i)\b(?:born(?: on)?|dob|d\.o\.b\.?|date of birth|birthday|birth\s?-?date|b'?-?day)\s*(?:is|:|"
                    r"-|on)?\s*"
                    r"(\d{4}[/.-]\d{1,2}[/.-]\d{1,2}|\d{1,2}[/. -]\d{1,2}[/. -]\d{2,4}"
                    r"|\d{1,2}(?:st|nd|rd|th)?(?:\s+of)?[\s-]+[a-z]{3,9},?[\s-]+\d{2,4}|[a-z]{3,9}\s+\d{1,2}(?:st|nd|"
                    r"rd|th)?,?\s+\d{4})")
# a run of digits that may be an id: 9 or more digits, alone or in groups (checked in _long_number)
_DIGITS = re.compile(r"(?<![\w-])(?:\+?\d|\(\+?\d{2,5}\)\s?)[\d -]{7,24}\d(?![\w-])")
_PHONE_WORD = re.compile(r"(?i)\b(?:call|ring|phone|ph|mob|mobile|cell|contact|whatsapp|reach|"
                         r"number)\b(?:\W+\w+){0,2}\W*$"
                         r"|^\s*(?:is|was)\s+(?:my|the|our)\s+(?:\w+\s+)?(?:number|no|phone|mobile)\b")
_NOT_PHONE_WORD = re.compile(r"(?i)\b(?:ref|reference|txn|transaction|utr|payment|upi|order|account|a/c|card|id)\b")
# any six digits that look like a pincode, but not an order number or an amount
# six digits after a place name: "Kolkata 700091", "Pune-411001"
_PLACE_PINCODE = re.compile(r"\b([A-Z][a-z]{2,})(?:\s[A-Z][a-z]+)?\s?[-,]?\s?([1-9]\d{5})(?![\w-])")
_ORDER_BEFORE = re.compile(r"(?i)\b(?:order|orders|ord|invoice|bill)\b(?:\W+\w+){0,2}\W*$")
_NOT_PLACES = {"order", "ord", "no", "number", "rs", "id", "ref", "invoice", "bill", "total", "amount", "paid", "txn",
               "transaction", "payment", "upi", "account", "card", "case", "ticket", "otp", "code", "pay"}
_ANY_PINCODE = re.compile(r"(?i)(?<!\w)(?<!\d-)(?<!ord-)(?<!₹)(?<!₹ )(?<!rs\.)(?<!rs )(?<!rs\. )(?<!#)(?<!no\. )"
                          r"(?<!order )(?<!order no )(?<!order no\. )(?<!order number )(?<!order id )"
                          r"[1-8]\d{2}\s?\d{3}(?![\w-])(?!\s*(?:paise|rupees|rs\b|inr\b))")
_NUMBER_WORD = r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|double\s+\w+|triple\s+\w+)"
_SPELLED_PHONE = re.compile(rf"(?i)\b{_NUMBER_WORD}(?:[\s,-]+{_NUMBER_WORD}){{6,}}\b")
_DOT = r"(?:dot|\[dot\]|\(dot\))"
_SPELLED_EMAIL = re.compile(rf"(?i)\b[\w.]+(?:\s+{_DOT}\s+\w+)*\s+(?:at|\[at\]|"
                            rf"\(at\))\s+\w+(?:\s+{_DOT}\s+[a-z]{{2,}})+\b")
_STREET_WORD = (r"(?:cross|main|road|rd|street|st|lane|layout|nagar|sector|block|stage|phase|colony|apartments?|"
                r"enclave|"
                r"circle|avenue|marg|path|chowk|ganj|zila|bazaa?r|gall?i|peth|pura|puram|halli|wadi|vihar|bagh|kunj|"
                r"salai|veedhi|nivas|niwas|bhavan|sadan|extension|chawl|mohalla|floor)")
_HOUSE = re.compile(r"(?i)\b(?:flat|house|h\.?\s?no|door|plot|apartment|apt|room|villa|block|tower|wing)\b\.?"
                    r"\s*(?:no\.?|number|#)?\s*[-:]?\s*\w*\d[\w/-]*|#\s?\d{1,4}[a-z]?\b")
# "C-476, Kaul Apartments": only with an address after it
_FLAT_ID = re.compile(r"\b[A-Za-z]-?\d{1,4}[A-Za-z]?(?=\s*,)")
_STREET = re.compile(rf"(?i)\b\d+\w*\s+(?:[a-z][\w.]*\s+){{0,3}}{_STREET_WORD}\b")
# "15/992, Chatterjee Street": a house number, a comma, and a street
_HOUSE_COMMA = re.compile(rf"(?i)(?<![\w/.-])\d{{1,5}}(?:/\d{{1,5}})?[a-z]?\s*[,\n]\s*(?:[a-z][\w.']*\s+){{0,3}}"
                          rf"{_STREET_WORD}\b")
# "deliver to 205, Bhat Lane": a house number after words that give an address
_ADDRESS_CUE = re.compile(r"(?i)\b(?:address(?:\s+is)?|deliver(?:ed)?(?:\s+it)?\s+(?:to|at)|"
                          r"(?:house|home|flat|place)\s+is(?:\s+at)?|send\s+(?:it|this|them|the\s+\w+)\s+to|"
                          r"ship(?:\s+it)?\s+to|live\s+at|stay\s+at|left\s+at|dropped\s+at|went\s+to|i'?m\s+at|"
                          r"i\s+am\s+at)\s*[:-]?\s*(?=\d{1,5}(?:/\d{1,5})?[a-z]?\s*[,\n]\s*[a-z])")
_HOUSE_NUMBER = re.compile(r"\d{1,5}(?:/\d{1,5})?[A-Za-z]?")
_PIECE = re.compile(r"\s*[,\n]\s*([^,.!?\n]{1,60})")
_PIECE_NUMBER = re.compile(r"\s*\d{1,5}(?:/\d{1,5})?[A-Za-z]?\s*")  # "flat 4B, 00/79, ...": another house number
_ADDRESS_PART = re.compile(rf"(?i)\b(?:{_STREET_WORD}|society|residency|towers?|heights|bengaluru|bangalore|mumbai|"
                           rf"delhi|"
                           r"chennai|hyderabad|pune|kolkata|gurgaon|noida)\b|\b\d{6}\b")
_PLACE_NAME = re.compile(r"\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?(?:\s*-?\s*\d{6})?\s*")
_NAME_CUE = re.compile(r"(?:\b(?:[Ii]'?m|[Ii] am|[Mm]y name is|[Nn]ame is|[Nn]ame:|[Nn]ame\s*-|[Nn]ame|[Tt]his is|"
                       r"[Rr]egards|[Rr]e?gds|[Tt]hanks|[Tt]hx|[Cc]heers|[Ii]t'?s\s+me|"
                       r"[Cc]ontact\s+person)\s*[,:-]?\s+)([A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+){0,2})(?![A-Za-z])")
_RELATION = (r"(?:wife|husband|son|daughter|brother|sister|mother|mom|mum|father|dad|friend|neighbou?r|colleague|uncle|"
             r"aunt|aunty|cousin|maid|cook|driver|roommate|flatmate|landlord|tenant|nephew|niece|grandmother|"
             r"grandfather|grandma|grandpa)")
_NAME_BEFORE = re.compile(rf"(?<![A-Za-z])([A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+){{0,2}})[ \t]+(?:here|speaking|this side|"
                          rf"is\s+my\s+{_RELATION})\b")
_NAME_LOWER = re.compile(r"(?i:\b(?:my\s+name\s+is|name\s+is|name\s*[:-]|contact\s+person\s*[:-]?|it'?s\s+me|"
                         r"regards\s*[,:-]?|re?gds\s*[,:-]?))[ \t]*"
                         r"([a-z]+(?:[ \t]+[a-z]+){0,2})")
_PERSON_CUE = re.compile(rf"(?:\b[Mm]y\s+{_RELATION}|\b[Oo]ur\s+{_RELATION}|\b(?:received|collected|taken|signed|"
                         r"accepted|ordered|placed|booked|paid)\s+by|\bdelivered\s+to|\bin\s+the\s+name\s+of|"
                         r"\b[Aa]ccount\s+holder:?|\b(?:given|gave\s+it|handed(?:\s+it)?(?:\s+over)?)\s+to|"
                         r"\b(?:[Tt]ell|[Aa]sk|"
                         r"[Nn]amed|[Cc]alled|[Cc]ustomer)|\b(?:[Mm]r|[Mm]rs|[Mm]s|[Dd]r|[Ss]hri|[Ss]mt|[Ss]ri)\.?|"
                         r"\b(?:rider|"
                         r"delivery\s+(?:boy|guy|man|person|partner|executive|agent)|agent|executive)),?\s+"
                         r"([A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+){0,2})(?![A-Za-z])")
# lowercase words that come before a surname-like word without being a name ("with sharma ji")
_NOT_FIRST_NAMES = set("""
the a an my your our his her their its this that these those to by for from with at in on of and or but not no is
was are were be been has have had do did does done sir madam dear mister hi hello hey thanks thank please pls plz ok
okay yes also very just only then than there here where when why how what which who whom said told tell ask asked
call called named gave given got get received collected took taken wife husband son daughter brother sister mother
mom mum father dad friend neighbour neighbor uncle aunt aunty cousin maid cook driver rider delivery boy guy man
agent executive staff guard customer order ordered item items refund money amount store shop team support mart
hivemart about after before again all any because but can could did even every into like more most much never new
now off old once one other out over same see should some still such sure two up us use want was way well will would
yet ji bhai didi bhaiya anna akka saab sahab mr mrs ms dr shri smt sri
""".split())
# capitalised words that follow a cue without being a name
_NOT_NAMES = {
    "A", "About", "Again", "Also", "Always", "An", "Angry", "Annoyed", "Asking", "At", "Back", "Calling", "Charged",
    "Care", "Confused", "Customer", "Disappointed", "Done", "English", "Expecting", "Facing", "Fed", "Fine",
    "Frustrated", "From",
    "Getting", "Glad", "Going", "Good", "Grateful", "Happy", "Having", "Hello", "Here", "Hey", "Hi", "HiveMart",
    "HiveMind", "Hoping", "Hungry", "In", "Just", "Looking", "Mad", "Missing", "Never", "Not", "Now", "Ok", "Okay",
    "On", "Order", "Ordered", "Please", "Really", "Refund", "Reporting", "Requesting", "Sad", "Shocked", "So",
    "Service", "Shop", "Sorry", "Still", "Store", "Support", "Supposed", "Sure", "Talking", "Team", "Telling", "Thank",
    "Thankful", "Thanks", "The", "Tired",
    "Trying", "Unhappy", "Upset", "Very", "Waiting", "Writing", "Your",
    # after "delivered to", "the customer": places at the door and plain verbs are not names
    "Block", "Door", "Flat", "Front", "Gate", "Had", "Has", "Is", "Lobby", "Main", "Reception", "Security", "Tower",
    "Was", "Will", "Wing",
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


RECENT_ORDERS = 5


def order_words(backend) -> set[str]:
    """the words of the items and offer codes in the customer's recent orders: a model's find made only of them is
    an item or a code, not a name ("Sunrise Farms", "FREEDEL"). the first call the business does not answer ends the
    asking (no more waits): the words found so far, and the finds made of other words stay hidden."""
    words: set[str] = set()
    try:
        rows = backend.my_orders(RECENT_ORDERS)["orders"]
    except (BackendError, NotFound):
        return words
    for row in rows:
        try:
            order = backend.order(row["order_id"])
        except (BackendError, NotFound):
            break
        names = [line["name"] for line in order.get("lines") or []] + [order.get("coupon_code") or ""]
        words |= {w.lower() for name in names for w in re.findall(r"[A-Za-z]{2,}", name)}
    return words


def address_spans(text: str) -> list[tuple[int, int]]:
    """an address starts at a house or floor number, a numbered street, or a house number after words that give an
    address, and runs on over the comma-separated pieces after it while they look like parts of an address"""
    starts = [(m.start(), m.end()) for m in [*_HOUSE.finditer(text), *_STREET.finditer(text),
                                             *_HOUSE_COMMA.finditer(text)]]
    starts += [(n.start(), n.end()) for m in _ADDRESS_CUE.finditer(text) if (n := _HOUSE_NUMBER.match(text, m.end()))]
    starts += [(m.start(), m.end()) for m in _FLAT_ID.finditer(text)
               if (piece := _PIECE.match(text, m.end())) and _ADDRESS_PART.search(piece.group(1))]
    spans = []
    for start, end in starts:
        while piece := _PIECE.match(text, end):
            body = piece.group(1)
            if _PLACE_NAME.fullmatch(body) or _PIECE_NUMBER.fullmatch(body):
                end = piece.end()
                continue
            parts = list(_ADDRESS_PART.finditer(body))
            if not parts:  # "..., Indiranagar please": the place name, and stop
                place = _PLACE_NAME.match(body)
                end = piece.start(1) + len(place.group(0).rstrip()) if place else end
                break
            end = piece.start(1) + parts[-1].end()
            if body[parts[-1].end():].strip():  # "..., Kolkata 700091 please": up to the last part, and stop
                break
            end = piece.end()
        spans.append((start, end))
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _id_shaped(value: str) -> bool:
    """9 or more digits written as one run, after a country code, in fours (an aadhaar, a card) or as a phone
    number; not two short numbers side by side ("orders 100311 100312")"""
    digits = re.sub(r"\D", "", value)
    if value.startswith("("):  # an area code in brackets: a landline
        return 10 <= len(digits) <= 13
    groups = [len(g) for g in re.split(r"[ -]+", value.lstrip("+")) if g]
    if not 9 <= len(digits) <= 19:
        return False
    if value.startswith("+") or len(groups) == 1:
        return True
    if all(g == 4 for g in groups[:-1]) and groups[-1] in (3, 4):
        return True
    return 10 <= len(digits) <= 11 and groups in ([5, 5], [3, 3, 4], [2, 4, 4], [3, 4, 4], [4, 3, 3], [4, 6],
                                                    [3, 7], [3, 8], [4, 7], [5, 6])


def _title(word: str) -> bool:
    return word[:1].isupper() and word[1:].islower()


def surname_spans(text: str) -> list[tuple[int, int]]:
    """a name with no cue: a common surname after a first name, both capitalised ("Mitali Bose", with one middle
    name at most) or both lowercase ("devansh yadav")"""
    words = list(re.finditer(r"[A-Za-z]+", text))
    spans = []
    for i, w in enumerate(words[1:], 1):
        last, first = w.group(0), words[i - 1]
        if last.lower() not in SURNAMES or text[first.end():w.start()] != " ":
            continue
        name = first.group(0)
        if _title(last) and _title(name) and name not in _NOT_NAMES and name.lower() not in _NOT_FIRST_NAMES:
            start = first.start()
            middle = words[i - 2] if i >= 2 else None
            if (middle and text[middle.end():first.start()] == " " and _title(middle.group(0))
                    and middle.group(0) not in _NOT_NAMES and middle.group(0).lower() not in _NOT_FIRST_NAMES):
                start = middle.start()
            spans.append((start, w.end()))
        elif last.islower() and name.islower() and len(name) >= 3 and name not in _NOT_FIRST_NAMES:
            spans.append((first.start(), w.end()))
    return spans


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


Finder = Callable[[str], list]  # text -> finds with .start, .end and .kind (pii_finder.PiiFinder)
_EDGE = " \t\r\n.,;:!?'\"()"


def _expand(token: str, vault: PiiVault) -> str:
    """a token's value as first written: a value the patterns took may hold an earlier token"""
    return _TOKEN.sub(lambda m: _expand(m.group(0), vault) if m.group(0) in vault.entries else m.group(0),
                      vault.entries[token][1])


def _pieces(original: str, text: str, vault: PiiVault) -> list[tuple[int, int, str | None]] | None:
    """the patterns' text as pieces of the original: (start, end, the token that hides it or none). none when the
    tokens do not give back the original"""
    pieces: list[tuple[int, int, str | None]] = []
    at = pos = 0
    for m in [*_TOKEN.finditer(text), None]:
        literal = text[pos:m.start() if m else len(text)]
        if original[at:at + len(literal)] != literal:
            return None
        if literal:
            pieces.append((at, at + len(literal), None))
        at += len(literal)
        if m is None:
            break
        if m.group(0) not in vault.entries:
            return None
        value = _expand(m.group(0), vault)
        if original[at:at + len(value)] != value:
            return None
        pieces.append((at, at + len(value), m.group(0)))
        at, pos = at + len(value), m.end()
    return pieces if at == len(original) else None


def _only_words(value: str, words: set[str]) -> bool:
    found = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", value)]
    return bool(found) and all(w in words for w in found)


def _swapped(swap: Callable[[str, str], str], kind: str) -> Callable[[re.Match], str]:
    return lambda match: swap(kind, match.group(0))


def _with_finds(original: str, text: str, finds: list, vault: PiiVault, swap: Callable[[str, str], str],
                keep: Callable[[], set[str]] | None) -> str:
    """the patterns' text with every part of a model's find that no token hides yet hidden too. a find made only of
    words from `keep` (asked once, and only when a find would hide something) stays"""
    pieces = _pieces(original, text, vault)
    if pieces is None:  # the finds cannot be placed: each one's words are hidden wherever they are written
        words = keep() if keep and finds else set()
        for find in sorted(finds, key=lambda f: f.start - f.end):
            value = original[find.start:find.end].strip(_EDGE)
            if value and not _only_words(value, words):
                text = re.sub(rf"(?<![\w<]){re.escape(value)}(?![\w>])", _swapped(swap, find.kind), text)
        return text
    parts = []  # (start, end, find): within one piece of the original no token hides
    for find in finds:
        for start, end, token in pieces:
            if token is None and start < find.end and find.start < end:
                a, b = max(start, find.start), min(end, find.end)
                while a < b and original[a] in _EDGE:
                    a += 1
                while b > a and original[b - 1] in _EDGE:
                    b -= 1
                if re.search(r"[A-Za-z0-9]", original[a:b]):
                    parts.append((a, b, find))
    if parts and keep is not None:
        words = keep()
        parts = [(a, b, f) for a, b, f in parts if not _only_words(original[f.start:f.end], words)]
    if not parts:
        return text
    out = []
    for start, end, token in pieces:
        if token is not None:
            out.append(token)
            continue
        at = start
        for a, b, find in sorted((p for p in parts if start <= p[0] < end), key=lambda p: p[0]):
            if b <= at:
                continue
            a = max(a, at)
            out += [original[at:a], swap(find.kind, original[a:b])]
            at = b
        out.append(original[at:end])
    return "".join(out)


def guard(text: str, vault: PiiVault, known: Known = (), finder: Finder | None = None,
          keep: Callable[[], set[str]] | None = None) -> GuardResult:
    """`finder`: the local models (none: the patterns alone). `keep`: the words a model's find may be made of and
    still stay (order_words)"""
    text = neutralise_markup(text)[:MAX_MESSAGE_CHARS]
    original = text
    finds = finder(text) if finder is not None else []
    found: dict[str, int] = {}
    flags: list[str] = []

    def swap(kind: str, value: str) -> str:
        found[kind] = found.get(kind, 0) + 1
        return vault.token_for(kind, value)

    # the customer's own details first, longest first, so a name is not cut into its first name
    for kind, value in sorted({(k, v) for k, v in known if v}, key=lambda kv: -len(kv[1])):
        text = re.sub(rf"(?i)(?<!\w){re.escape(value)}(?!\w)", _swapped(swap, kind), text)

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

    def cvv(match: re.Match) -> str:
        if "contains_payment_credential" not in flags:
            flags.append("contains_payment_credential")
        return match.group(0)[: match.start(1) - match.start(0)] + swap("CVV", match.group(1))

    def pincode(match: re.Match) -> str:
        return match.group(0)[: match.start(1) - match.start(0)] + swap("PINCODE", match.group(1))

    # cards first: a card number holds runs of digits a phone pattern could take
    text = _CARD.sub(card, text)
    text = _EMAIL.sub(lambda m: swap("EMAIL", m.group(0)), text)
    text = _UPI.sub(lambda m: swap("UPI", m.group(0)), text)
    text = _PHONE.sub(lambda m: swap("PHONE", m.group(0)), text)
    text = _CARD_LAST4.sub(last4, text)
    text = _CVV.sub(cvv, text)
    text = _PINCODE.sub(pincode, text)

    def aadhaar(match: re.Match) -> str:
        near = _AADHAAR_WORD.search(text[max(0, match.start() - 40):match.end() + 20])
        real = match.group(1)[0] not in "01" and verhoeff_ok("".join(match.groups()))
        return swap("AADHAAR", match.group(0)) if real or near else match.group(0)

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

    def name_before(match: re.Match) -> str:  # "Hello Rahul Rao here": a greeting in front is not the name
        words = match.group(1).split()
        while words and words[0] in _NOT_NAMES:
            words.pop(0)
        if not words:
            return match.group(0)
        value = " ".join(words)
        at = match.group(0).rfind(value)
        return match.group(0)[:at] + swap("NAME", value) + match.group(0)[at + len(value):]

    def name_lower(match: re.Match) -> str:  # "name - ravi kumar. refund ...": the words up to one that is not a name
        words = []
        for word in match.group(1).split():
            if word.lower() in _NOT_FIRST_NAMES:
                break
            words.append(word)
        if not words:
            return match.group(0)
        value = " ".join(words)
        return match.group(0)[: match.start(1) - match.start(0)] + match.group(1).replace(value, swap("NAME", value), 1)

    def long_number(match: re.Match) -> str:
        value = match.group(0)
        before, after = text[max(0, match.start() - 30):match.start()], text[match.end():match.end() + 30]
        phone = (10 <= len(re.sub(r"\D", "", value)) <= 13 and not _NOT_PHONE_WORD.search(before)
                 and (_PHONE_WORD.search(before) or _PHONE_WORD.search(after)))
        if not (phone or _id_shaped(value)):  # "on 12 3885297969": the long run inside is still hidden
            return re.sub(r"(?<!\d)\d{9,19}(?!\d)", lambda m: swap("NUMBER", m.group(0)), value)
        return swap("PHONE" if phone else "NUMBER", value)

    def any_pincode(match: re.Match) -> str:  # "my order number is 100311" is an order, not a pincode
        if _ORDER_BEFORE.search(text[max(0, match.start() - 30):match.start()]):
            return match.group(0)
        return swap("PINCODE", match.group(0))

    def place_pincode(match: re.Match) -> str:
        if match.group(1).lower() in _NOT_PLACES or match.group(1) in _NOT_NAMES:
            return match.group(0)
        return match.group(0)[: match.start(2) - match.start(0)] + swap("PINCODE", match.group(2))

    text = _AADHAAR.sub(aadhaar, text)
    text = _ACCOUNT.sub(after_words("BANK_ACCOUNT"), text)
    text = _PAN.sub(lambda m: swap("PAN", m.group(0)), text)
    text = _IFSC.sub(lambda m: swap("IFSC", m.group(0)), text)
    text = _BIRTH.sub(after_words("BIRTH_DATE"), text)
    text = _DIGITS.sub(long_number, text)
    text = _SPELLED_EMAIL.sub(lambda m: swap("EMAIL", m.group(0)), text)
    text = _SPELLED_PHONE.sub(lambda m: swap("PHONE", m.group(0)), text)
    for start, end in reversed(address_spans(text)):
        text = text[:start] + swap("ADDRESS", text[start:end]) + text[end:]
    text = _PLACE_PINCODE.sub(place_pincode, text)
    text = _ANY_PINCODE.sub(any_pincode, text)
    text = _NAME_CUE.sub(name, text)
    text = _PERSON_CUE.sub(name, text)
    text = _NAME_BEFORE.sub(name_before, text)
    text = _NAME_LOWER.sub(name_lower, text)
    for start, end in reversed(surname_spans(text)):
        text = text[:start] + swap("NAME", text[start:end]) + text[end:]
    if finds:
        text = _with_finds(original, text, finds, vault, swap, keep)
    return GuardResult(sanitised_text=text.strip(), flags=flags, pii_found=found)
