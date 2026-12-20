"""matching the items a customer named to the lines of their order (blueprint 3.3, step 1: deterministic). plain
code, no model: "paneer and the butter" -> the paneer line and the butter line, or no line when nothing fits.

a word fits a line when it is the same as a word of the line's name, or close to it (a typo), or the start of it.
a mention that is a line's whole name (a button's words) names that line; lines of one name are one item.
otherwise it names the line whose product fits most of its words, a word that fits as written counting before one
that fits as a typo ("rice" is the rice, not the ice cream); when lines of two names still fit equally well, it
names them all and is marked unclear. pack sizes and filler words do not count.

the brand a line's name starts with says nothing of the product: "Green Valley Bananas" is not the Green Valley
coriander. it only tells two lines apart whose product fits alike, or names the one line of that brand when the mention
has no other word. a mention with the brand and too few of the product's words is marked unclear, not refused. so is
one that fits in part, and by typos only ("green tea" and the Greek yogurt).

the items a model read from a message are kept only if every word of them is one the customer wrote (in_words).
"""

import re
from difflib import SequenceMatcher

FILLER = {"the", "a", "an", "of", "my", "and", "pack", "packet", "packets", "pcs", "pc", "g", "kg", "ml", "l", "x",
          "one", "two", "some", "item", "items", "from", "order", "bottle", "box", "bag", "something", "thing",
          "things", "stuff", "product", "products"}
CLOSE = 0.8      # how alike two words must be to count as the same word with a typo
ENOUGH = 0.5     # the share of a mention's product words that must fit a line
MOST_BRAND_WORDS = 4
NO_FIT = (0.0, 0, 0, False)


def words(text: str) -> list[str]:
    found = [w for w in re.findall(r"[a-z]+", text.lower()) if w not in FILLER and len(w) > 1]
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in found]


def _as_written(word: str, name_words: list[str]) -> bool:
    """the word fits as it is (the same word, or the start of one), not as a typo."""
    return any(word == other or (len(word) >= 4 and other.startswith(word)) for other in name_words)


def _fits(word: str, name_words: list[str]) -> bool:
    return _as_written(word, name_words) or (
        len(word) >= 4 and any(SequenceMatcher(None, word, other).ratio() >= CLOSE for other in name_words))


def _name_words(line: dict) -> tuple[list[str], list[str]]:
    """the words of the product, and of the brand its name starts with (none when the line's brand is not known)."""
    name, brand = re.sub(r"\(.*?\)", " ", line["name"]), line.get("brand") or ""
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
    places, found = set(), []
    for brand in brands:
        for i in range(len(mine)):
            for j in range(i + 1, min(i + MOST_BRAND_WORDS, len(mine)) + 1):
                if _spells(mine[i:j], brand):
                    places.update(range(i, j))
                    found.append(brand)
    return places, found


def _fit(mine: list[str], line: dict, in_brand: set[int]) -> tuple[float, int, int, bool] | None:
    """how well a mention fits a line, the first number counting most: the share of its product words that fit the
    product; its words that fit the name, the brand included; those that fit as written, not as a typo; and whether
    that is enough to go by: all its product words fit, or one does as written. None when it has brand words only."""
    product, brand = _name_words(line)
    fits = [_fits(w, product) for w in mine]
    if all(fits[i] for i in in_brand):  # a brand's name that is also a word of this product
        in_brand = set()
    counted = [fit for i, (w, fit) in enumerate(zip(mine, fits)) if i not in in_brand and (fit or not _fits(w, brand))]
    if not counted:
        return None if mine else NO_FIT
    name = product + brand
    return (sum(counted) / len(counted), sum(_fits(w, name) for w in mine), sum(_as_written(w, name) for w in mine),
            all(counted) or any(_as_written(w, product) for i, w in enumerate(mine) if i not in in_brand))


def _same_name(mention: str, name: str) -> bool:
    return " ".join(mention.lower().split()) == " ".join(name.lower().split())


def match(mentions: list[str], lines: list[dict]) -> tuple[list[dict], list[str]]:
    """(one row per mention that names a line: the mention, the lines it names, whether it was unclear;
    the mentions that name no line)."""
    named, unmatched, by_brand = [], [], []
    brand_of = [_name_words(line)[1] for line in lines]
    brands = [list(b) for b in dict.fromkeys(map(tuple, brand_of)) if b]
    for mention in mentions:
        same = [line for line in lines if _same_name(mention, line["name"])]
        if same:
            named.append({"mention": mention, "lines": same, "unclear": False})
            continue
        mine = words(mention)
        in_brand, whole = _brands_in(mine, brands)
        fits = [_fit(mine, line, in_brand) for line in lines]
        best = max((fit for fit in fits if fit is not None), default=NO_FIT)
        if best[0] >= ENOUGH:
            hits = [line for line, fit in zip(lines, fits) if fit is not None and fit[:3] == best[:3]]
            # lines of one name are one item to the customer: only lines of two names leave it unclear
            named.append({"mention": mention, "lines": hits,
                          "unclear": not best[3] or len({line["name"] for line in hits}) > 1})
            continue
        some = [line for line, fit, brand in zip(lines, fits, brand_of)
                if fit is not None and fit[0] > 0 and brand in whole]
        alone = [(line, brand in whole) for line, fit, brand in zip(lines, fits, brand_of)
                 if fit is None and any(_fits(w, brand) for w in mine)]
        if some:
            named.append({"mention": mention, "lines": some, "unclear": True})
        elif alone:  # no product is named: one line of the whole brand, or a question
            hits = [line for line, in_full in alone if in_full]
            by_brand.append({"mention": mention, "lines": hits or [line for line, _ in alone],
                             "unclear": len({line["name"] for line in hits}) != 1})
            named.append(by_brand[-1])
        else:
            unmatched.append(mention)
    if unmatched:  # "Green Valley" and "bananas" read apart: the brand may belong to the item that is not there
        for row in by_brand:
            row["unclear"] = True
    return named, unmatched


def same_item(one: str, other: str) -> bool:
    """two mentions can be of one item: they share a word, past the words both start with ("Green Valley bananas" and
    "Green Valley coriander" are two items, "brown bread" and "brown bread slices" one)."""
    a, b = words(one), words(other)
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
    return list(dict.fromkeys(found)) if found and all(found) else None


def claimed_lines(mentions: list[str], lines: list[dict]) -> tuple[list[dict], list[str], bool]:
    """the order lines the mentions name, each once, in order; the mentions that name none; whether any was unclear."""
    named, unmatched = match(mentions, lines)
    seen, out = set(), []
    for row in named:
        for line in row["lines"]:
            if line["line_no"] not in seen:
                seen.add(line["line_no"])
                out.append(line)
    return sorted(out, key=lambda line: line["line_no"]), unmatched, any(r["unclear"] for r in named)
