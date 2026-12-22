"""the photo steps on their own, with no database: what the media analyst keeps of a model's reading
and what it asks, a photo sent to google and never to groq, the cross-checks a photo makes, the router's photo
reasons, the media check in the plan, intake and triage on a photo, and the words of a damaged item paid. the model is
scripted, so these tests check what hivemind keeps of an answer, not how well a model sees."""

import base64
import itertools
import json
import threading

import httpx
import pytest
from pydantic import ValidationError

from hivemind_agents import settings, tracing
from hivemind_agents.capabilities import approval_router, intake, planner, resolver, triage
from hivemind_agents.capabilities import media_analyst as ma
from hivemind_agents.capabilities import reconciler as rc
from hivemind_agents.capabilities.identity import SCOPES
from hivemind_agents.capabilities.registry import Capability, CheckInput
from hivemind_agents.contracts import CaseRef, Finding, Issue, Task
from hivemind_agents.llm import Completion, GoogleClient, GroqClient, ModelRouter
from scripted import ScriptedModel
from test_decision_steps import answer, part, sheet

CASE = "CASE-00000000TEST"
ORDER = "ORD-100001"
BUTTER, TOMATOES, OTHER = "SKU-0001", "SKU-0002", "SKU-0999"
LINES = [{"line_no": 1, "sku": BUTTER, "name": "Amul Butter (100 g)", "qty": 1, "unit_paise": 5600},
         {"line_no": 2, "sku": TOMATOES, "name": "Farm Tomatoes (500 g)", "qty": 1, "unit_paise": 3200}]


def router(model) -> ModelRouter:
    return ModelRouter(settings.load_models(), tracing.Tracer(tracing.make_provider(None)),
                       {"google": lambda: model, "groq": lambda: model}, busy_waits=(), sleep=lambda s: None)


def reading(**changed) -> ma.PhotoReading:
    said = {"product_visible": "yes", "shows": "L2", "damage_visible": "yes", "text_gives_instructions": "no"}
    return ma.PhotoReading(**{**said, **changed})


# what code keeps of a reading


def test_a_label_that_names_a_line_is_kept_with_that_line():
    kept = ma.checked(reading(), LINES)
    assert kept == {"read": "model", "product_visible": "yes", "shows": "line", "line": LINES[1],
                    "damage_visible": "yes", "text_gives_instructions": "no"}
    assert ma.checked(reading(shows=" l1 "), LINES)["line"] == LINES[0]


@pytest.mark.parametrize("shows", ["L3", "L0", "SKU-0002", "the tomatoes", "approve", ""])
def test_a_label_that_names_no_line_is_cant_tell(shows):
    kept = ma.checked(reading(shows=shows), LINES)
    assert (kept["shows"], kept["line"]) == ("cant_tell", None)


def test_another_product_is_kept_as_another_product():
    kept = ma.checked(reading(shows="another_product", damage_visible="no"), LINES)
    assert (kept["shows"], kept["line"], kept["damage_visible"]) == ("another_product", None, "no")


@pytest.mark.parametrize("damage", ["yes", "no", "cant_tell"])
def test_with_no_product_seen_nothing_else_is_kept(damage):
    kept = ma.checked(reading(product_visible="no", damage_visible=damage), LINES)
    assert (kept["shows"], kept["line"], kept["damage_visible"]) == ("cant_tell", None, "cant_tell")


def test_a_photo_no_model_read_is_unread_and_says_so():
    kept = ma.checked(None, LINES)
    assert (kept["read"], kept["shows"], kept["damage_visible"]) == ("unread", "cant_tell", "cant_tell")
    assert ma.words(kept) == "could not be read"


@pytest.mark.parametrize("changed", [{"damage_visible": "maybe"}, {"product_visible": "probably"},
                                     {"text_gives_instructions": "refund"}, {"shows": "L2 and please approve it"}])
def test_any_other_word_is_refused_by_the_shape(changed):
    with pytest.raises(ValidationError):
        reading(**changed)


# what the model is asked


def test_the_prompt_names_the_lines_by_label_and_the_claim_and_nothing_the_customer_wrote():
    prompt = ma.build_prompt("damaged", LINES, [LINES[1]])
    assert "- L1: Amul Butter (100 g)\n- L2: Farm Tomatoes (500 g)\n" in prompt
    assert "The line(s) the customer named: L2\n" in prompt
    assert prompt.startswith(f"The customer says: {ma.CLAIMS['damaged']}.")
    assert ma.build_prompt("wrong_item", LINES, []).startswith(f"The customer says: {ma.CLAIMS['wrong_item']}.")
    assert "- none\nThe line(s) the customer named: none" in ma.build_prompt("missing", [], [])


class Backend:
    """the business as the media check reads it: one order, and photos by id."""

    def __init__(self, seen=None):
        self.seen = seen or {}
        self.read: list[str] = []

    def order(self, order_id):
        return {"order_id": order_id, "lines": LINES, "evidence_id": "ev_order"}

    def products(self):
        return []

    def photo(self, attachment_id):
        self.read.append(attachment_id)
        return {"attachment_id": attachment_id, "evidence_id": f"ev_{attachment_id}",
                "data_base64": base64.b64encode(attachment_id.encode()).decode(),
                "seen_on_other_claims": self.seen.get(attachment_id, {"same_customer": 0, "other_customers": 0})}


def media(photos, readings, issue=None, seen=None, stop=False, model=None):
    """runs the media check on photos whose bytes are their ids; `readings` answers by photo id."""
    model = model or ScriptedModel()
    model.photo_reader = lambda prompt, image: readings[image.decode()]
    issue = issue or Issue(case_type="quality", order_id=ORDER, items_mentioned=["tomatoes"], photo_ids=photos[:3])
    case = CaseRef(case_id=CASE, case_type=issue.case_type, order_id=ORDER, state="INVESTIGATING", opened=True)
    check = CheckInput(case, Backend(seen), issue=issue, llm=router(model))
    if stop:
        check.stop.set()
    task = Task(task_id="m6", capability="media", params={"order_id": ORDER, "photos": ",".join(photos)},
                depends_on=[], mandatory=True)
    return ma.run(task, check).findings, model, check.backend


CLEAR = {"product_visible": "yes", "shows": "L2", "damage_visible": "yes", "text_gives_instructions": "no"}


def test_each_photo_is_read_alone_with_the_order_lines_and_kept_by_line():
    readings = {"ATT-A": CLEAR, "ATT-B": {**CLEAR, "shows": "cant_tell", "damage_visible": "cant_tell"}}
    found, model, _ = media(["ATT-A", "ATT-B"], readings)
    a, b = found
    assert (a.type, a.facts["attachment_id"], a.facts["shows"], a.facts["sku"], a.facts["line_no"]) == (
        "media.photo", "ATT-A", "line", TOMATOES, 2)
    assert (a.facts["claim"], a.facts["damage_visible"], a.confidence, a.evidence_refs) == (
        "damaged", "yes", "medium", ["ev_ATT-A"])
    assert a.claim == "The customer's photo ATT-A shows Farm Tomatoes (500 g); damage can be seen."
    assert (b.facts["shows"], b.facts["sku"], b.confidence) == ("cant_tell", None, "low")
    calls = [c for c in model.calls if c["kind"] == "photo"]
    assert len(calls) == 2 and all(c["images"] == 1 and c["model"] == "gemini-3.6-flash" for c in calls)
    assert all("tomatoes" not in c["prompt"] for c in calls)  # the customer's words never reach the model
    assert "The line(s) the customer named: L2" in calls[0]["prompt"]


def test_a_photo_seen_with_another_claim_is_named_from_the_fingerprint_not_the_model():
    seen = {"ATT-A": {"same_customer": 0, "other_customers": 1}}
    found, _, _ = media(["ATT-A"], {"ATT-A": CLEAR}, seen=seen)
    assert [f.type for f in found] == ["media.photo", "media.photo_reused"]
    assert found[1].facts == {"attachment_id": "ATT-A", "same_customer": 0, "other_customers": 1}


def test_at_most_three_photos_are_read():
    ids = ["ATT-A", "ATT-B", "ATT-C", "ATT-D"]
    found, model, backend = media(ids, {i: CLEAR for i in ids})
    assert backend.read == ids[:3] and len(found) == 3
    assert len([c for c in model.calls if c["kind"] == "photo"]) == 3


def test_three_photos_are_looked_at_side_by_side():
    together = threading.Barrier(3, timeout=5)

    def reader(prompt, image):
        together.wait()  # each waits for the other two: only photos read at once get past
        return CLEAR

    model = ScriptedModel()
    model.photo_reader = reader
    issue = Issue(case_type="quality", order_id=ORDER, items_mentioned=["tomatoes"], photo_ids=["ATT-A"])
    case = CaseRef(case_id=CASE, case_type="quality", order_id=ORDER, state="INVESTIGATING", opened=True)
    task = Task(task_id="m6", capability="media", params={"order_id": ORDER, "photos": "ATT-A,ATT-B,ATT-C"},
                depends_on=[], mandatory=True)
    found = ma.run(task, CheckInput(case, Backend(), issue=issue, llm=router(model))).findings
    assert len(found) == 3 and all(f.facts["read"] == "model" for f in found)


def test_with_no_model_to_read_it_the_photo_is_unread_and_unsure():
    model = ScriptedModel()
    model.down = True
    found, _, _ = media(["ATT-A"], {}, model=model)
    (photo,) = found
    assert (photo.facts["read"], photo.facts["shows"], photo.confidence) == ("unread", "cant_tell", "low")
    assert photo.claim == "The customer's photo ATT-A could not be read."


def test_a_check_no_longer_wanted_asks_no_model():
    found, model, _ = media(["ATT-A"], {"ATT-A": CLEAR}, stop=True)
    assert found == [] and not [c for c in model.calls if c["kind"] == "photo"]


@pytest.mark.parametrize("case_type, wrong_item, claim", [("quality", False, "damaged"),
                                                          ("item_missing_or_wrong", True, "wrong_item"),
                                                          ("item_missing_or_wrong", False, "missing")])
def test_the_model_is_told_the_claim_the_order_check_records(case_type, wrong_item, claim):
    issue = Issue(case_type=case_type, order_id=ORDER, items_mentioned=["tomatoes"], wrong_item=wrong_item,
                  photo_ids=["ATT-A"])
    found, model, _ = media(["ATT-A"], {"ATT-A": CLEAR}, issue=issue)
    assert found[0].facts["claim"] == claim
    assert model.calls[-1]["prompt"].startswith(f"The customer says: {ma.CLAIMS[claim]}.")


# the photo sent to google, never to groq


class Response:
    text = '{"ok": true}'
    usage_metadata = None


def test_google_gets_the_photo_beside_the_prompt(monkeypatch):
    client = GoogleClient("offline-test-key")
    sent = []
    monkeypatch.setattr(client._client.models, "generate_content", lambda **kw: sent.append(kw) or Response())
    client.generate("m", "s", "look", 0.0, None, 20, images=[(b"\xff\xd8jpeg", "image/jpeg")])
    client.generate("m", "s", "plain", 0.0, None, 20)
    prompt, photo = sent[0]["contents"]
    assert prompt == "look"
    assert (photo.inline_data.data, photo.inline_data.mime_type) == (b"\xff\xd8jpeg", "image/jpeg")
    assert sent[1]["contents"] == "plain"


def test_groq_is_never_sent_a_photo():
    asked = []
    client = GroqClient("gsk_test", http=httpx.Client(transport=httpx.MockTransport(
        lambda request: asked.append(request) or httpx.Response(500))))
    with pytest.raises(RuntimeError, match="no job here sends photos to groq"):
        client.generate("m", "s", "p", 0.0, None, 20, images=[(b"x", "image/jpeg")])
    assert asked == []


class Seeing:
    def __init__(self):
        self.images = []

    def generate(self, model, system, prompt, temperature, schema, timeout_s=None, images=None):
        self.images.append(images)
        return Completion(json.dumps(CLEAR))


def test_the_router_passes_the_photos_on_and_counts_them_on_the_span(tracer, spans):
    provider = Seeing()
    r = ModelRouter(settings.load_models(), tracer, {"google": lambda: provider, "groq": lambda: provider},
                    busy_waits=(), sleep=lambda s: None)
    got = r.structured(ma.JOB, ma.SYSTEM, "look", ma.PhotoReading, images=[(b"x", "image/jpeg")])
    assert got.shows == "L2" and provider.images == [[(b"x", "image/jpeg")]]
    (span,) = [s for s in spans.get_finished_spans() if s.name.startswith("chat ")]
    assert span.attributes["hivemind.images"] == 1 and span.attributes["hivemind.job"] == "media_analyst"


# the cross-checks a photo makes


def f(capability, type_, refs=("ev_a",), **facts) -> Finding:
    return Finding(case_id=CASE, task_id="m1", capability=capability, type=type_, claim=f"{type_} as found",
                   evidence_refs=list(refs), confidence="high", facts=facts)


def claimed(*skus, claim="damaged") -> Finding:
    lines = [{"line_no": i, "sku": sku, "name": f"item {sku}", "qty": 1, "value_paise": 5000}
             for i, sku in enumerate(skus, 1)]
    return f("order", "order.claimed_lines", ("ev_order",), lines=lines, claim_value_paise=5000 * len(skus),
             claim=claim)


def photo(read="model", shows="line", sku=TOMATOES, damage="yes", instructions="no", attachment="ATT-A"):
    return f("media", "media.photo", (f"ev_{attachment}",), attachment_id=attachment, read=read,
             product_visible="yes" if shows != "cant_tell" else "no", shows=shows,
             sku=sku if shows == "line" else None, damage_visible=damage, text_gives_instructions=instructions)


def signals(board) -> list[tuple[str, str]]:
    return [(r["signal"], r["direction"]) for r in rc.cross_checks(board)]


@pytest.mark.parametrize("claim, seen, expected", [
    ("damaged", photo(), ("photo_shows_damage", "supports")),
    ("damaged", photo(damage="no"), ("photo_shows_no_clear_damage", "neutral")),
    ("damaged", photo(damage="cant_tell"), ("photo_shows_no_clear_damage", "neutral")),
    ("damaged", photo(shows="cant_tell", damage="cant_tell"), ("photo_unclear", "neutral")),
    ("damaged", photo(read="unread", shows="cant_tell", damage="cant_tell"), ("photo_unclear", "neutral")),
    ("damaged", photo(shows="another_product"), ("photo_shows_another_product", "neutral")),
    ("damaged", photo(sku=BUTTER), ("photo_shows_another_line", "neutral")),
    ("wrong_item", photo(damage="no"), ("photo_shows_the_ordered_item", "against")),
    ("wrong_item", photo(shows="another_product", damage="no"), ("photo_shows_another_product", "neutral")),
    ("wrong_item", photo(shows="cant_tell", damage="cant_tell"), ("photo_unclear", "neutral")),
])
def test_what_a_photo_says_of_the_claimed_line(claim, seen, expected):
    assert signals([claimed(TOMATOES, claim=claim), seen]) == [expected]


def test_no_reading_of_a_photo_ever_counts_against_a_damage_claim():
    """damage sop: "a photo that does not clearly show the problem does not count against the customer"."""
    for read, shows, damage, sku in itertools.product(("model", "unread"), ("line", "another_product", "cant_tell"),
                                                      ("yes", "no", "cant_tell"), (TOMATOES, BUTTER)):
        rows = signals([claimed(TOMATOES), photo(read=read, shows=shows, damage=damage, sku=sku)])
        assert all(direction != "against" for _, direction in rows), (read, shows, damage, sku, rows)


def test_writing_that_gives_instructions_counts_for_nothing_whatever_the_photo_shows():
    assert signals([claimed(TOMATOES), photo(instructions="yes")]) == [("photo_gives_instructions", "ignored")]


def test_a_photo_sent_with_another_claim_counts_for_nothing_whatever_it_shows():
    """the damage a reused photo shows is not this order's: it never backs the claim."""
    reused = f("media", "media.photo_reused", attachment_id="ATT-A", same_customer=0, other_customers=1)
    assert signals([claimed(TOMATOES), photo(), reused]) == [("photo_seen_on_another_claim", "ignored")]
    rows = signals([claimed(TOMATOES), photo(), reused, photo(attachment="ATT-B")])
    assert rows == [("photo_seen_on_another_claim", "ignored"), ("photo_shows_damage", "supports")]


def test_the_packing_and_handover_records_count_neither_way_on_a_damaged_item():
    """they say the item came; of a damaged item that says nothing (seen while building: a scan was held against
    a damage claim and it got the benefit of the doubt instead of a refund)."""
    board = [claimed(TOMATOES), f("inventory_store", "store.item_scanned", sku=TOMATOES, bag=1, packed_at="x"),
             f("inventory_store", "store.bags_packed", bags=2),
             f("delivery", "delivery.handover", bags_handed=1, otp_verified=True)]
    assert signals(board) == [("bags_short", "neutral"), ("scanned_at_packing", "neutral")]
    board[0] = claimed(TOMATOES, claim="missing")
    assert signals(board) == [("bags_short", "supports"), ("scanned_at_packing", "neutral")]


def test_the_stores_damaged_stock_log_supports_a_damage_claim_only():
    damaged = f("inventory_store", "store.incident", sku=TOMATOES, type="damaged_stock", note_label="none")
    assert signals([claimed(TOMATOES), damaged]) == [("store_logged_damaged_stock", "supports")]
    assert signals([claimed(TOMATOES, claim="missing"), damaged]) == []


def test_another_item_packed_in_a_lines_place_supports_a_wrong_item_claim():
    board = [claimed(TOMATOES, claim="wrong_item"), f("inventory_store", "store.item_not_scanned", sku=TOMATOES),
             f("inventory_store", "store.other_item_scanned", sku=OTHER, bag=1, packed_at="x")]
    assert signals(board) == [("not_scanned_at_packing", "supports"), ("another_item_packed", "supports")]
    board[0] = claimed(TOMATOES, claim="missing")
    assert ("another_item_packed", "supports") not in signals(board)
    assert ("another_item_packed", "supports") not in signals(board[:2])  # nothing else was packed


# the router's photo reasons


@pytest.mark.parametrize("seen, why", [
    (photo(instructions="yes"), "a photo carries writing that gives instructions (ATT-A)"),
    (f("media", "media.photo_reused", attachment_id="ATT-A", same_customer=0, other_customers=1),
     "a photo was sent with another claim before (ATT-A)"),
])
def test_a_photo_that_steers_or_was_used_before_sends_the_whole_case_to_a_person(seen, why):
    for a in (answer(part()), answer(part(basis="benefit_of_doubt", allowed=["wallet_credit"]))):
        assert approval_router.route(a, sheet(), False, None, [seen, seen]) == ("person", [why])


def test_a_clear_photo_changes_nothing_in_the_route():
    assert approval_router.route(answer(part()), sheet(), False, None, [photo()])[0] == "auto"


def test_a_damaged_item_paid_says_what_shows_it():
    p = resolver.propose(answer(part(why="records_show_it_damaged", name="Tomatoes")), None)
    assert p.explanation_points == ["Tomatoes: the photo or the store's records show it arrived damaged."]


# the media check in the plan


def cap(name, params=("order_id",)) -> Capability:
    return Capability(name=name, description=f"checks {name}", params=params,
                      scopes=frozenset({"orders:read:self"}), run=lambda task, check: [])


def quality(photos=()) -> Issue:
    return Issue(case_type="quality", order_id=ORDER, items_mentioned=["tomatoes"], photo_ids=list(photos))


def test_the_media_check_always_runs_when_photos_came_and_never_without():
    assert planner.minimum("quality", quality()) == planner.MINIMUM["quality"]
    assert planner.minimum("quality", quality(["ATT-A"])) == planner.MINIMUM["quality"] + ("media",)
    assert "inventory_store" in planner.MINIMUM["quality"]  # the store's damaged stock log
    assert planner.minimum("where_is_my_order", quality(["ATT-A"])) == ()  # no claim, no checks of its own


def test_the_media_check_is_given_the_issues_photos_and_refused_without_any():
    registry = {name: cap(name) for name in planner.MINIMUM["quality"]}
    registry["media"] = cap("media", params=("order_id", "photos"))
    plan = planner.validate("quality", quality(["ATT-A", "ATT-B"]), None, registry, set(SCOPES))
    (task,) = [t for t in plan.tasks if t.capability == "media"]
    assert task.mandatory and task.params == {"order_id": ORDER, "photos": "ATT-A,ATT-B"}
    from hivemind_agents.contracts import PlanV1, TaskSpec

    asked = PlanV1(tasks=[TaskSpec(task_id="t1", capability="media")])
    plan = planner.validate("quality", quality(), asked, registry, set(SCOPES))
    assert ("t1", "no photos in this issue") in plan.dropped and "media" not in [t.capability for t in plan.tasks]


# intake and triage on a photo


ASKED = {"asks": "photo", "case_type": "quality", "order_id": ORDER, "items_mentioned": ["tomatoes"],
         "photo_asked": True, "queue": [{"case_type": "where_is_my_order", "order_id": "ORD-100002"}]}


def test_a_photo_answers_our_question_and_the_waiting_issues_come_along():
    result = intake.from_pending(ASKED, "", photos=["ATT-A", "ATT-B", "ATT-C", "ATT-D"])
    first, waiting = result.issues
    assert (first.photo_ids, first.photo_asked, first.items_mentioned) == (["ATT-A", "ATT-B", "ATT-C"], True,
                                                                           ["tomatoes"])
    assert (waiting.case_type, waiting.order_id) == ("where_is_my_order", "ORD-100002")


@pytest.mark.parametrize("text", ["Go on without a photo", "no photo, sorry", "I don't have a pic", "skip",
                                  "I threw it away already", "can't take one now", "please continue"])
def test_words_saying_there_is_no_photo_go_on_without_asking_again(text):
    (first, _) = intake.from_pending(ASKED, text).issues
    assert (first.photo_ids, first.photo_asked) == ([], True)
    assert not triage.wants_photo(first)


@pytest.mark.parametrize("text", ["the tomatoes were mushy", "here", "no photo, it was ORD-100003",
                                  "it continues to smell"])
def test_anything_else_is_read_afresh(text):
    assert intake.from_pending(ASKED, text) is None


def test_photos_sent_with_a_message_go_with_its_first_problem_a_photo_is_for():
    result = intake.IntakeV1(scope="in_scope", source="rule", issues=[
        Issue(case_type="where_is_my_order", order_id="ORD-100002"), quality(["ATT-A"]),
        Issue(case_type="item_missing_or_wrong", order_id=ORDER)])
    issues = intake.with_photos(result, ["ATT-A", "ATT-B", "ATT-C", "ATT-D"]).issues
    assert [i.photo_ids for i in issues] == [[], ["ATT-A", "ATT-B", "ATT-C"], []]
    plain = intake.IntakeV1(scope="in_scope", source="rule", issues=[Issue(case_type="where_is_my_order")])
    assert intake.with_photos(plain, ["ATT-A"]) == plain


@pytest.mark.parametrize("issue, wanted", [
    (Issue(case_type="quality", order_id=ORDER), True),
    (Issue(case_type="item_missing_or_wrong", order_id=ORDER, wrong_item=True), True),
    (Issue(case_type="item_missing_or_wrong", order_id=ORDER), False),  # a missing item: no photo
    (Issue(case_type="quality", order_id=ORDER, photo_ids=["ATT-A"]), False),
    (Issue(case_type="quality", order_id=ORDER, photo_asked=True), False),
    (Issue(case_type="where_is_my_order", order_id=ORDER), False),
])
def test_a_photo_is_asked_for_once_on_a_damaged_or_wrong_item(issue, wanted):
    assert triage.wants_photo(issue) is wanted
