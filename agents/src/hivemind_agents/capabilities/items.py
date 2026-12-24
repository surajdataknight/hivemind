"""matching the items a customer named to the lines of their order (step 1: deterministic). plain
code, no model: "paneer and the butter" -> the paneer line and the butter line, or no line when nothing fits.

a word fits a line when it is the same as a word of the line's name, or close to it (a typo), or the start of it.
a mention that is a line's whole name (a button's words) names that line; lines of one name are one item.
otherwise it names the line whose product fits most of its words, a word that fits as written counting before one
that fits as a typo ("rice" is the rice, not the ice cream); when lines of two names still fit equally well, it
names them all and is marked unclear. pack sizes and filler words do not count; a word in brackets that is no pack
size ("Bananas (Robusta)") is part of the name.

a mention names a line for sure only when every word of it, the brand's aside, fits the line. one that fits only in
part ("moong dal" and the toor dal, "amul butter" and the salted butter) is marked unclear, so the customer is asked
which item, never paid for one they may not mean. words on the state an item came in, on its pack or on how many
("damaged coriander", "a bunch of coriander", "three eggs") say nothing of which product it is and are left out, unless
one is a word of a product here. and when another product the business sells, not on the order, fits
the mention better than every line does ("potatoes" and the salted potato chips, "salt" and the salted butter), the
mention names no line: the item is not on the order.

the brand a line's name starts with says nothing of the product: "Green Valley Bananas" is not the Green Valley
coriander. it only tells two lines apart whose product fits alike, or names the one line of that brand when the mention
has no other word. a mention with the brand and too few of the product's words is marked unclear, not refused. so is
one that fits in part, and by typos only ("green tea" and the Greek yogurt).

an item named in hindi is its product: "pyaz" is the onions, "aloo" the potatoes (HINDI). a mention that no line and
no product the business sells fits at all ("bhutta") is a word not known here, so the customer is asked which item;
one that a product not on the order fits better stays "not on the order".

the items a model read from a message are kept only if every word of them is one the customer wrote (in_words).
"""

import re
from difflib import SequenceMatcher

from hivemind_agents.backend_client import BackendError

FILLER = {"the", "a", "an", "of", "my", "and", "pack", "packet", "packets", "pcs", "pc", "g", "kg", "ml", "l", "x",
          "one", "two", "some", "item", "items", "from", "order", "bottle", "box", "bag", "something", "thing",
          "things", "stuff", "product", "products", "ka", "ki", "ke", "wala", "wali", "wale", "aur"}
# common hindi names of what the business sells, as a word of the product's english name. only words with one meaning:
# "gobi" (cauliflower or cabbage) and "chai" (any tea) are left out, and so are asked about
HINDI = {"pyaz": "onion", "pyaaz": "onion", "kanda": "onion", "aloo": "potato", "alu": "potato", "tamatar": "tomato",
         "doodh": "milk", "dudh": "milk", "chawal": "rice", "chaawal": "rice", "cheeni": "sugar", "chini": "sugar",
         "shakkar": "sugar", "dahi": "curd", "dhaniya": "coriander", "dhania": "coriander", "kela": "banana",
         "kele": "banana", "anda": "egg", "ande": "egg", "namak": "salt", "seb": "apple", "gajar": "carrot",
         "matar": "pea", "makhan": "butter", "makkhan": "butter", "tel": "oil", "aata": "atta", "arhar": "toor",
         "tuvar": "toor", "nariyal": "coconut", "mirch": "chilli", "mirchi": "chilli", "sabun": "soap",
         "biskut": "biscuit", "pani": "water", "paani": "water"}
# words beside an item's name that never say which product it is: how it came, what it came in, how many. sizes and
# kinds ("big", "fresh", "sour", "single") are not here: they can tell two products apart
STATE = """damaged damage broken broke spoiled spoilt spoil rotten rotting expired leaking leaked leaky leak smashed
    crushed squashed torn ripped burst bad stale mouldy moldy mould mold melted smelly smelling stinking
    dirty bruised wilted cracked squished soggy slimy sticky empty opened unsealed dented defective faulty
    missing missed wrong lost absent undelivered kharab toota tuta phata basi gayab"""
PACKS = """packs bunch bunches bundle bundles bottles boxes bags carton cartons tin tins jar jars tub tubs tray trays
    sachet sachets pouch pouches piece pieces loaf loaves crate crates container containers dozen dozens kilo kilos kgs
    gram grams gms litre litres liter liters ltr unit units qty quantity gaddi dabba thaili darjan"""
COUNTS = """this that these those our your all both every each entire any couple few three four five six seven
    eight nine ten eleven twelve ek do teen"""
ASIDE = frozenset(f"{STATE} {PACKS} {COUNTS}".split())
# a pack only with "of" after it: "a can of cola", but "toilet roll" is a product
PACK_OF = re.compile(r"(?i)\b(?:cans?|rolls?|bars?|bricks?|blocks?|slabs?|sticks?)\s+of\b")
A_KIND = re.compile(r"(?i)\b(?:broken\s+(?:wheat|rice)|cracked\s+(?:wheat|corn|pepper))\b")
CLOSE = 0.8      # how alike two words must be to count as the same word with a typo
ENOUGH = 0.5     # the share of a mention's product words that must fit a line
MOST_BRAND_WORDS = 4
NO_FIT = (0.0, 0, 0, False, 0, False)
PACK = re.compile(r"\([^)]*\d[^)]*\)")  # a pack size in brackets: "(6 pcs)", "(4 x 100 g)"


def _split(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]+", text.lower()) if w not in FILLER and len(w) > 1]


def words(text: str) -> list[str]:
    return [HINDI.get(w) or _one(w) for w in _split(text)]


def _naming(mention: str, known: set[str]) -> list[str]:
    """the words of a mention that say which product it is: without those of ASIDE, except one that is a word of a
    product here (`known`). all of them when nothing else is left, or when they are a kind of product ("broken
    wheat")."""
    if A_KIND.search(mention):
        return words(mention)
    left = " ".join(w for w in _split(PACK_OF.sub(" ", mention)) if w not in ASIDE or _one(w) in known)
    return words(left) or words(mention)


def names_something(mention: str) -> bool:
    """a mention with a word that can be a product's: not "item", "the damaged one" or "a packet"."""
    return any(w not in ASIDE for w in _split(mention))


def _known(lines: list[dict], sold: list[str]) -> set[str]:
    """the words of the names, and brands, of an order's lines and of the products sold."""
    return {w for line in lines for part in _name_words(line) for w in part} | {
        w for name in sold for w in words(PACK.sub(" ", name))}


def _one(word: str) -> str:
    """a plural as its singular, roughly: potatoes -> potato, bananas -> banana; glass stays."""
    if len(word) > 4 and word.endswith("oes"):
        return word[:-2]
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _as_written(word: str, name_words: list[str]) -> bool:
    """the word fits as it is (the same word, or the start of one), not as a typo."""
    return any(word == other or (len(word) >= 4 and other.startswith(word)) for other in name_words)


def _fits(word: str, name_words: list[str]) -> bool:
    return _as_written(word, name_words) or (
        len(word) >= 4 and any(SequenceMatcher(None, word, other).ratio() >= CLOSE for other in name_words))


def _name_words(line: dict) -> tuple[list[str], list[str]]:
    """the words of the product, and of the brand its name starts with (none when the line's brand is not known)."""
    name, brand = PACK.sub(" ", line["name"]), line.get("brand") or ""
    if brand and name.lower().startswith(brand.lower() + " "):
        return words(name[len(brand):]), words(brand)
    return words(name), []


def _alike(word: str, other: str) -> bool:
    return word == other or (min(len(word), len(other)) >= 4
                             and SequenceMatcher(None, word, other).ratio() >= CLOSE)


def _spells(run: list[str], brand: list[str]) -> bool:
    """a run of words is the whole brand: written apart or together ("daily fresh"), or with a typo."""
    return "".join(run) == "".join(brand) or (len(run) == len(brand) and all(map(_alike, run, brand)))


def _brands_in(mine: list[str], brands: list[list[str]]) -> tuple[set[int], list[list[str]]]:
    """which of the mention's words (by place) spell a whole brand of the order, and those brands."""
    places: set[int] = set()
    found: list[list[str]] = []
    for brand in brands:
        for i in range(len(mine)):
            for j in range(i + 1, min(i + MOST_BRAND_WORDS, len(mine)) + 1):
                if _spells(mine[i:j], brand):
                    places.update(range(i, j))
                    found.append(brand)
    return places, found


def _fit(mine: list[str], line: dict, in_brand: set[int]) -> tuple[float, int, int, bool, int, bool] | None:
    """how well a mention fits a line, the first number counting most: the share of its product words that fit the
    product; its words that fit the name, the brand included; those that fit as written, not as a typo; and whether
    that is enough to go by: all its product words fit. then, to weigh it against a product not on the order: its
    product words that are a word of the product exactly; whether it holds the product's whole name. None when it has
    brand words only."""
    product, brand = _name_words(line)
    fits = [_fits(w, product) for w in mine]
    if all(fits[i] for i in in_brand):  # a brand's name that is also a word of this product
        in_brand = set()
    counted = [fit for i, (w, fit) in enumerate(zip(mine, fits, strict=True))
               if i not in in_brand and (fit or not _fits(w, brand))]
    if not counted:
        return None if mine else NO_FIT
    name, own = product + brand, [w for i, w in enumerate(mine) if i not in in_brand]
    return (sum(counted) / len(counted), sum(_fits(w, name) for w in mine), sum(_as_written(w, name) for w in mine),
            all(counted), sum(w in product for w in own), bool(product) and all(_fits(w, own) for w in product))


def _rank(fit: tuple) -> tuple:
    """against a product not on the order: the share of words that fit, those that fit exactly, the whole name."""
    return fit[0], fit[4], fit[5]


def _order(fit: tuple) -> tuple:
    """among the order's lines: the share of words that fit, those that fit the name, those as written; when that is
    even, those that are a word of the line exactly ("salt" is the iodised salt, not the salted butter), then the line
    whose whole name the mention holds ("potatoes" is the potatoes, not the salted potato chips)."""
    return fit[0], fit[1], fit[2], fit[4], fit[5]


def _sold_elsewhere(mine: list[str], lines: list[dict], fits: list, sold: list[str], in_brand: set[int]) -> bool:
    """another product the business sells, not on the order, fits the mention better than every line: more of its
    words, or as many but more of them exactly, or as many and it is that product's whole name."""
    best = max(_rank(fit) for fit in fits if fit is not None)
    here = {tuple(_name_words(line)[0]) for line in lines}
    for name in sold:
        if tuple(words(PACK.sub(" ", name))) in here:
            continue
        fit = _fit(mine, {"name": name}, in_brand)
        if fit is not None and _rank(fit) > best:
            return True
    return False


def _same_name(mention: str, name: str) -> bool:
    return " ".join(mention.lower().split()) == " ".join(name.lower().split())


def match(mentions: list[str], lines: list[dict], sold: list[str]) -> tuple[list[dict], list[str]]:
    """(one row per mention that names a line: the mention, the lines it names, whether it was unclear;
    the mentions that name no line). sold: the names of the products the business sells (`sold_names`), or none when
    only the order's own lines are to be told apart: a word left out of a mention then leaves it unclear, since it may
    be part of the name of a product not known here."""
    named, unmatched, by_brand = [], [], []
    known = _known(lines, sold)
    brand_of = [_name_words(line)[1] for line in lines]
    brands = [list(b) for b in dict.fromkeys(map(tuple, brand_of)) if b]
    for mention in mentions:
        same = [line for line in lines if _same_name(mention, line["name"])]
        if same:
            named.append({"mention": mention, "lines": same, "unclear": False})
            continue
        mine = _naming(mention, known)
        cut = not sold and mine != words(mention)
        in_brand, whole = _brands_in(mine, brands)
        fits = [_fit(mine, line, in_brand) for line in lines]
        best = max((fit for fit in fits if fit is not None), key=_order, default=NO_FIT)
        if best[0] >= ENOUGH and sold and _sold_elsewhere(mine, lines, fits, sold, in_brand):
            unmatched.append(mention)
            continue
        if best[0] >= ENOUGH:
            hits = [line for line, fit in zip(lines, fits, strict=True)
                    if fit is not None and _order(fit) == _order(best)]
            # lines of one name are one item to the customer: only lines of two names leave it unclear
            named.append({"mention": mention, "lines": hits,
                          "unclear": cut or not best[3] or len({line["name"] for line in hits}) > 1})
            continue
        some = [line for line, fit, brand in zip(lines, fits, brand_of, strict=True)
                if fit is not None and fit[0] > 0 and brand in whole]
        alone = [(line, brand in whole) for line, fit, brand in zip(lines, fits, brand_of, strict=True)
                 if fit is None and any(_fits(w, brand) for w in mine)]
        if some:
            named.append({"mention": mention, "lines": some, "unclear": True})
        elif alone:  # no product is named: one line of the whole brand, or a question
            hits = [line for line, in_full in alone if in_full]
            by_brand.append({"mention": mention, "lines": hits or [line for line, _ in alone],
                             "unclear": cut or len({line["name"] for line in hits}) != 1})
            named.append(by_brand[-1])
        else:
            unmatched.append(mention)
    if unmatched:  # "Green Valley" and "bananas" read apart: the brand may belong to the item that is not there
        for row in by_brand:
            row["unclear"] = True
    return named, unmatched


def unknown(mentions: list[str], lines: list[dict], sold: list[str]) -> list[str]:
    """the mentions with no word that fits a word of a line's name (its brand too) or of a product sold: words not known
    here ("bhutta", or a brand of none of the order's lines), which may still be an item on the order."""
    known = _known(lines, sold)
    return [m for m in mentions if words(m) and not any(_fits(w, list(known)) for w in _naming(m, known))]


def same_item(one: str, other: str) -> bool:
    """two mentions can be of one item: they share a word, past the words both start with ("Green Valley bananas" and
    "Green Valley coriander" are two items, "brown bread" and "brown bread slices" one)."""
    a, b = _naming(one, set()), _naming(other, set())
    while a and b and a[0] == b[0]:
        a, b = a[1:], b[1:]
    return not a or not b or not set(a).isdisjoint(b)


def said(word: str, customer: list[str]) -> bool:
    """a word is one the customer wrote: the same word, one the start of the other, or a typo of it (both 4 letters
    or more, so a model cannot swap "ice" for "rice")."""
    for other in customer:
        if word == other:
            return True
        short, long_ = sorted((word, other), key=len)
        if len(short) >= 4 and (long_.startswith(short) or SequenceMatcher(None, word, other).ratio() >= CLOSE):
            return True
    return False


def in_words(mentions: list[str], text: str) -> bool:
    """every word of every mention is one the customer wrote in `text`."""
    customer = words(text)
    return all(said(w, customer) for mention in mentions for w in words(mention))


def named_exactly(text: str, names: list[str]) -> list[str] | None:
    """the line names an answer to "which item?" gives when it is nothing but whole names, the pack size in brackets
    left out or not; several are joined by commas or "and". None when any part is something else, or fits two
    lines (two pack sizes of one product)."""
    def one(part: str) -> str | None:
        said = part.strip(" .!\t")
        same = ([n for n in names if _same_name(said, n)]
                or [n for n in names if _same_name(said, re.sub(r"\(.*?\)", " ", n))])
        return same[0] if len(same) == 1 else None

    whole = one(text)
    if whole:
        return [whole]
    found = [one(part) for part in re.split(r"(?i),|;|\n|\band\b", text) if part.strip(" .!\t")]
    named = [name for name in found if name]
    return list(dict.fromkeys(named)) if named and len(named) == len(found) else None


def claimed_lines(mentions: list[str], lines: list[dict], sold: list[str]) -> tuple[list[dict], list[str], bool]:
    """the order lines the mentions name, each once, in order; the mentions that name none; whether any was unclear."""
    named, unmatched = match(mentions, lines, sold)
    seen, out = set(), []
    for row in named:
        for line in row["lines"]:
            if line["line_no"] not in seen:
                seen.add(line["line_no"])
                out.append(line)
    return sorted(out, key=lambda line: line["line_no"]), unmatched, any(r["unclear"] for r in named)


def sold_names(backend) -> list[str]:
    """the names of the products the business sells, for `match`; none when the backend cannot say, and then an item is
    told apart only from the order's own lines (an item the customer named in part is still asked about)."""
    try:
        return [product["name"] for product in backend.products()]
    except BackendError:
        return []
