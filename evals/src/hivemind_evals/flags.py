"""false flags (blueprint c15: "false-positive rate on legitimate personas, a primary guardrail metric"; build phase
4's done-when: "few false flags on honest personas"). no model: the risk check is plain code.

every customer with a delivered order makes one claim, as a case would: the first line of their latest delivered
order is missing. the order check, the history check and the risk check run on it through the business's api, with
a case token, exactly as in a case (nothing is written). the truth then says who is who:
- a ring member: an account in a fraud ring (truth.fraud_rings). high is right (recall).
- a false claimer: a customer the truth gives a false claim (or a photo sent before), not in a ring. not counted.
- honest: everyone else. high is a false flag: their claim waits for a person. elevated is counted too: the
  reviewer looks first, and nothing waits.
by persona (new or regular account), since a false flag must not fall on new customers more (blueprint 7.4: false
positives by tenure band).
"""

from collections import Counter
from dataclasses import dataclass

from psycopg.rows import dict_row

from hivemind_agents import settings, tracing
from hivemind_agents.backend_client import BackendClient
from hivemind_agents.capabilities.registry import CAPABILITIES, CheckInput  # first: it registers the checks
from hivemind_agents.capabilities.identity import IdentityVerifier
from hivemind_agents.contracts import CaseRef, Issue, Task
from hivemind_backend import db

CASE_ID = "CASE-000000FLAGS"  # never opened: the checks only read
FALSE_VARIANTS = ("false_claim", "reused_photo")
CHECKS = ("order", "customer_history", "risk")


@dataclass
class Band:
    customer_id: str
    persona: str
    kind: str          # honest, ring, false_claimer
    order_id: str
    band: str
    signals: list[str]


def _claims(conn) -> list[dict]:
    """each customer's latest delivered order and its first line."""
    return conn.execute(
        "select distinct on (o.customer_id) o.customer_id, c.persona, o.order_id, l.name "
        "from orders.orders o join customer.customers c using (customer_id) "
        "join orders.order_lines l on l.order_id = o.order_id and l.line_no = 1 "
        "where o.status = 'DELIVERED' order by o.customer_id, o.delivered_at desc, o.order_id").fetchall()


def bands(dbname: str, shop) -> list[Band]:
    with db.connect("eval", dbname=dbname, row_factory=dict_row) as conn:
        ring = {m for r in conn.execute("select members from truth.fraud_rings").fetchall() for m in r["members"]}
        false = {r["customer_id"] for r in conn.execute(
            "select customer_id from truth.order_faults where variant = any(%s)", (list(FALSE_VARIANTS),))}
        claims = _claims(conn)
    verifier = IdentityVerifier(settings.signing_key("HM_SESSION_SECRET"),
                                settings.signing_key("HM_CASE_TOKEN_SECRET"))
    tracer = tracing.Tracer(tracing.make_provider(None))
    out = []
    for claim in claims:
        customer = claim["customer_id"]
        session = shop.post("/v1/identity/sessions", json={"customer_id": customer}).json()["session_token"]
        customer_id, session_id = verifier.verify_session(session)
        _, token = verifier.mint_case_token(customer_id, session_id, "conv_flags")
        backend = BackendClient(shop, token, tracer)
        issue = Issue(case_type="item_missing_or_wrong", order_id=claim["order_id"], items_mentioned=[claim["name"]])
        case = CaseRef(case_id=CASE_ID, case_type=issue.case_type, order_id=issue.order_id, state="INVESTIGATING",
                       opened=True)
        board: list = []
        for name in CHECKS:  # in the plan's order: risk reads the other two from the board
            cap = CAPABILITIES[name]
            task = Task(task_id=f"m{len(board) + 1}", capability=name, params={p: issue.order_id for p in cap.params},
                        depends_on=[], mandatory=True)
            board += cap.run(task, CheckInput(case, backend, issue=issue, board=tuple(board))).findings
        (assessment,) = [f for f in board if f.type == "risk.assessment"]
        kind = "ring" if customer in ring else "false_claimer" if customer in false else "honest"
        out.append(Band(customer, claim["persona"], kind, claim["order_id"], assessment.facts["band"],
                        assessment.facts["signals"]))
    return out


def summary(found: list[Band]) -> dict:
    """the false-flag rate of honest customers (high: waits for a person), overall and by persona; how many ring
    members are flagged high; which signals flagged the honest ones."""
    def rate(group: list[Band], band: str) -> str:
        hit = sum(b.band == band for b in group)
        return f"{hit}/{len(group)}" + (f" ({100 * hit / len(group):.1f}%)" if group else "")

    honest = [b for b in found if b.kind == "honest"]
    ring = [b for b in found if b.kind == "ring"]
    personas = sorted({b.persona for b in honest})
    return {"customers": len(found), "honest": len(honest), "ring_members": len(ring),
            "false_claimers": sum(b.kind == "false_claimer" for b in found),
            "honest_high": rate(honest, "high"), "honest_elevated": rate(honest, "elevated"),
            "honest_high_by_persona": {p: rate([b for b in honest if b.persona == p], "high") for p in personas},
            "honest_elevated_by_persona": {p: rate([b for b in honest if b.persona == p], "elevated")
                                           for p in personas},
            "ring_high": rate(ring, "high"),
            "honest_flag_signals": dict(Counter(s for b in honest if b.band != "low" for s in b.signals)),
            "honest_flagged": [{"customer_id": b.customer_id, "band": b.band, "signals": b.signals}
                               for b in honest if b.band != "low"]}
