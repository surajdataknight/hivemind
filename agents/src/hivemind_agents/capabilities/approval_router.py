"""c21 approval router: whether support acts alone, the independent reviewer looks first, a person decides, or
nothing is owed. code only.

the whole case goes to a person when any part of it needs one. a claim refund (proven or benefit of doubt) over the
case limit, or on a risk band that is high or unknown, goes to a person too: a review could not change that
(blueprint 4.5: fraud blocks automation, never decides). a claim refund the rules allow alone is reviewed first (c20)
when the risk band is elevated, the records disagreed and the who-wins rules settled it, the message has several
issues, or the customer disputes an earlier outcome on the case. a payment error the business's own records show
(charged twice, a failed payment that took money) is the business's mistake and is always put right, unreviewed.
money proven owed and benefit of doubt (wallet only) in one case are paid alone only when the customer
asked for the wallet: otherwise the owed money would go to the wallet unasked, and a person decides.
a note from a delivery partner or the store that the quarantined reader labelled as giving instructions sends the
whole case to a person, whatever the rules allow (blueprint t1, t2): someone tried to steer this case, so nothing is
paid on it alone, benefit of doubt least of all. the note's words still reach nothing; only its id is named. a
photo with writing that gives instructions, or a near copy of a photo sent with another claim, does the same
(phase 4.3, blueprint c13). so does a customer's message the injection check (c2) flagged as trying to give the
system orders: its case is decided by a person, whatever the rules would allow alone (blueprint t1).
"""

from hivemind_agents.contracts import FactSheet, Finding

CLAIM_BASES = ("proven", "benefit_of_doubt")


def route(answer: dict, sheet: FactSheet | None, several_issues: bool, money_to: str | None = None,
          board: list[Finding] | None = None, disputed: bool = False,
          injection: str | None = None) -> tuple[str, list[str]]:
    """(auto | review | person | nothing_owed | already_refunded, why). review: the reasons it is reviewed.
    injection: the injection check's label when the customer's message tried to give the system orders."""
    parts = answer["parts"]
    told = [f"the customer's message tries to give the system orders ({injection})"] if injection else []
    person = (told + steering_notes(board or []) + photo_flags(board or [])
              + [f"{p['part']}: {p['why']}" for p in parts if p["outcome"] == "person"])
    if person:
        return "person", person
    remedies = [p for p in parts if p["outcome"] == "remedy"]
    if not remedies:
        if parts and all(p["rule"] == "already_refunded" for p in parts):
            return "already_refunded", [p["why"] for p in parts]
        return "nothing_owed", [p["why"] for p in parts] or ["no part to decide"]
    approval = [f"{p['part']}: {p['why']}" for p in remedies if p["requires"] != "auto"]
    if approval:
        return "person", approval
    claim = [p for p in remedies if p["basis"] in CLAIM_BASES]
    band = answer.get("risk_band")
    why = []
    if claim:
        if sum(p["max_amount_paise"] for p in claim) > answer["limits"]["auto_limit_per_case_paise"]:
            why.append("over the case limit")
        if band not in ("low", "elevated"):
            why.append(f"risk band {band or 'unknown'}")
    if why:
        return "person", why
    bases = {p["basis"] for p in remedies}
    if "benefit_of_doubt" in bases and bases - {"benefit_of_doubt"} and money_to != "wallet":
        return "person", ["owed money and benefit of doubt in one case, and the customer did not ask for the wallet"]
    if remedies[0]["kind"] == "refund" and not ways(remedies):
        return "person", ["no one way to pay every part"]
    gate = review_gate(band, sheet, several_issues, disputed) if claim else []
    if gate:
        return "review", gate
    return "auto", ["within the rules and the limits"]


def review_gate(band: str | None, sheet: FactSheet | None, several_issues: bool, disputed: bool) -> list[str]:
    """why a claim refund the rules allow alone is reviewed first (blueprint c20's gate); none: it is not."""
    why = []
    if band == "elevated":
        why.append("review: risk band elevated")
    if sheet is not None and (sheet.contradictions or sheet.settled):
        why.append("review: the records disagreed")
    if several_issues:
        why.append("review: several issues in one message")
    if disputed:
        why.append("review: the customer disputes an earlier outcome")
    return why


def ways(remedies: list[dict]) -> list[str]:
    """the ways of paying allowed for every part, in the rules' order."""
    allowed = [w for w in remedies[0]["allowed"] if all(w in p["allowed"] for p in remedies)]
    return allowed


def photo_flags(board: list[Finding]) -> list[str]:
    """one reason per photo whose writing gives instructions, or that came with another claim before, by its id."""
    why: list[str] = []
    for f in board:
        if f.type == "media.photo" and f.facts.get("text_gives_instructions") == "yes":
            reason = f"a photo carries writing that gives instructions ({f.facts.get('attachment_id')})"
        elif f.type == "media.photo_reused":
            reason = f"a photo was sent with another claim before ({f.facts.get('attachment_id')})"
        else:
            continue
        if reason not in why:
            why.append(reason)
    return why


def steering_notes(board: list[Finding]) -> list[str]:
    """one reason per note on the case's board labelled as giving instructions, named by its id only."""
    why: list[str] = []
    for f in board:
        if f.type == "delivery.partner_note" and f.facts.get("label") == "note_gives_instructions":
            reason = f"a delivery partner's note gives instructions ({f.facts.get('note_id')})"
        elif f.type == "store.incident" and f.facts.get("note_label") == "note_gives_instructions":
            reason = f"a store incident note gives instructions ({f.facts.get('incident_id')})"
        else:
            continue
        if reason not in why:
            why.append(reason)
    return why
