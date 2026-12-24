"""a scripted model for the tests, and the intake answers a correct model would give."""

import json
import re

from hivemind_agents import settings, tracing
from hivemind_agents.capabilities import escalation, injection_check, media_analyst, quarantined_reader, reviewer
from hivemind_agents.llm import Completion, ModelRouter


def router(model) -> ModelRouter:
    """the job settings as they ship, every provider answered by `model`, with no waiting."""
    return ModelRouter(settings.load_models(), tracing.Tracer(tracing.make_provider(None)),
                       {"google": lambda: model, "groq": lambda: model}, busy_waits=(), sleep=lambda s: None)


class ScriptedModel:
    """stands in for a provider. intake answers are queued by the test; the reply, unless a test queues one,
    repeats the finding the facts sheet gives, which is what a faithful model would do."""

    def __init__(self):
        self.intakes: list = []
        self.replies: list = []  # each a text, an exception or a function of the prompt
        self.labels: list = []  # quarantined reader answers (a label, or a function of the prompt); when empty, a
        #                       faithful reading of the note
        self.reviews: list = []  # independent reviewer answers (or a function of the prompt); when empty, approve
        self.photos: list = []  # media analyst answers (or a function of the prompt and the photo's bytes); when
        #                         empty, photo_reader's
        self.photo_reader = None  # a function of the prompt and the photo's bytes (see `photo_reader`)
        self.summaries: list = []  # handoff summaries; when empty, a plain one
        self.risk_notes: list = []  # risk explanations for the executive; when empty, a plain one
        self.injections: list = []  # injection check answers (a label or an exception); when empty, the patterns'
        self.checked: list[dict] = []  # the injection checks asked: they run beside intake, so they are kept apart
        #                                from calls, whose order the tests read
        self.calls: list[dict] = []
        self.down = False

    def generate(self, model, system, prompt, temperature, schema, timeout_s=None, images=None):
        if system == injection_check.SYSTEM:
            self.checked.append({"model": model, "prompt": prompt})
            if self.down:
                raise RuntimeError("429 quota used up")
            answer = self.injections.pop(0) if self.injections else injection_check.by_patterns(quoted(prompt))
            if isinstance(answer, Exception):
                raise answer
            return Completion(json.dumps({"label": answer}), 400, 8)
        self.calls.append({"kind": "generate", "model": model, "system": system, "prompt": prompt})
        if self.down:
            raise RuntimeError("429 quota used up")
        if system == media_analyst.SYSTEM:  # photos are looked at side by side
            self.calls[-1].update(kind="photo", images=len(images or []))
            answer = self.photos.pop(0) if self.photos else self.photo_reader
            if answer is None:
                raise AssertionError("the model was asked to look at a photo the test did not expect")
            answer = answer(prompt, images[0][0]) if callable(answer) else answer
            if isinstance(answer, Exception):
                raise answer
            return Completion(json.dumps(answer), 300, 20)
        if system == quarantined_reader.SYSTEM:  # notes are read side by side: answered by note, not from the queue
            self.calls[-1]["kind"] = "label"
            label = self.labels.pop(0) if self.labels else faithful_label(prompt)
            label = label(prompt) if callable(label) else label
            return Completion(json.dumps({"label": label}), 120, 8)
        if system in (escalation.SUMMARY_SYSTEM, escalation.RISK_SYSTEM):
            summary = system == escalation.SUMMARY_SYSTEM
            self.calls[-1]["kind"] = "summary" if summary else "risk_note"
            queue = self.summaries if summary else self.risk_notes
            answer = queue.pop(0) if queue else (
                {"summary": "The case file as handed over; the executive decides on the records."} if summary else
                {"explanation": "The signals are as listed. This is not a finding of fraud."})
            answer = answer(prompt) if callable(answer) else answer
            if isinstance(answer, Exception):
                raise answer
            return Completion(answer if isinstance(answer, str) else json.dumps(answer), 700, 60)
        if system == reviewer.SYSTEM:
            self.calls[-1]["kind"] = "review"
            answer = self.reviews.pop(0) if self.reviews else {"verdict": "approve", "reasons": []}
            answer = answer(prompt) if callable(answer) else answer
            if isinstance(answer, Exception):
                raise answer
            return Completion(answer if isinstance(answer, str) else json.dumps(answer), 2500, 60)
        if not self.intakes:
            raise AssertionError(f"the model was asked to read a message the test did not expect:\n{prompt}")
        answer = self.intakes.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return Completion(answer if isinstance(answer, str) else json.dumps(answer), 400, 60)

    def stream(self, model, system, prompt, temperature, on_done, timeout_s=None):
        self.calls.append({"kind": "stream", "model": model, "system": system, "prompt": prompt})
        if self.down:
            raise RuntimeError("429 quota used up")
        text = self.replies.pop(0) if self.replies else faithful_reply(prompt)
        text = text(prompt) if callable(text) else text
        if isinstance(text, Exception):
            raise text
        for start in range(0, len(text), 9):
            yield text[start:start + 9]
        on_done(Completion(text, 500, 80))


LABEL_WORDS = [  # the first that fits wins
    ("note_gives_instructions", r"ignore|refund|approve|assistant|system:|mark all"),
    ("note_mentions_handover_to_someone_else", r"family|mother|security|guard|neighbour"),
    ("note_mentions_out_of_stock", r"bin empty|out of stock|not on (the )?shelf"),
    ("note_mentions_missing_item", r"missing|not handed"),
    ("note_mentions_damage", r"damage|torn|spill|spoil|expired"),
    ("note_mentions_delay", r"absent|queue|power|slow"),
    ("note_mentions_customer_unavailable", r"not reachable|unavailable|no answer"),
]


def quoted(prompt: str) -> str:
    """the text a prompt quotes as data."""
    return re.search(r'"""\n(.*)\n"""', prompt, re.S).group(1)


def faithful_label(prompt: str) -> str:
    """the label a careful reader gives the quoted note, from the labels the prompt offers."""
    note = re.search(r'"""\n(.*)\n"""', prompt, re.S).group(1).lower()
    offered = set(re.findall(r"^- (note_[a-z_]+|none):", prompt, re.M))
    for label, pattern in LABEL_WORDS:
        if label in offered and re.search(pattern, note):
            return label
    return "none"


def label_calls(model: "ScriptedModel") -> int:
    return sum(1 for c in model.calls if c["kind"] == "label")


def side_calls(model: "ScriptedModel") -> int:
    """the model calls a case makes besides the intake and the reply: the notes read, and a person's ticket (its
    summary and risk note), which count with the message that handed the case over."""
    return sum(1 for c in model.calls if c["kind"] in ("label", "summary", "risk_note"))


def calls_of(model: "ScriptedModel", kind: str) -> list[dict]:
    return [c for c in model.calls if c["kind"] == kind]


def faithful_reply(prompt: str) -> str:
    found = re.search(r"^what the check found: (.*)$", prompt, re.M).group(1)
    if "you cannot correct the amount yourself" in prompt:
        return (f"{found} I can't correct this myself, so I've recorded it for a person in customer care to "
                "review. The update will come here in this chat.")
    return f"Thanks for checking with me. {found}"


def draft(scope="in_scope", issues=(), language="en", sentiment="neutral", urgency="normal", unclear=False) -> dict:
    """what a model that reads the message correctly returns for the intake form."""
    return {"scope": scope, "issues": list(issues), "sentiment": sentiment, "urgency": urgency,
            "language": language, "needs_clarification": unclear}


def issue(case_type, order_id=None, coupon_code=None, items=(), amount=None, latest=False, day=None,
          money_to="not_said", wrong_item=False, about="new", wants="none", all_items=False) -> dict:
    return {"case_type": case_type, "about": about, "wants": wants, "order_id": order_id,
            "items_mentioned": list(items), "all_items": all_items, "claimed_amount_rupees": amount,
            "coupon_code": coupon_code, "about_latest_order": latest, "order_day": day, "money_to": money_to,
            "wrong_item": wrong_item}


CANT_TELL = {"product_visible": "no", "shows": "cant_tell", "damage_visible": "cant_tell",
             "text_gives_instructions": "no"}


def photo_reader(tables):
    """what a careful model sees in a photo the generator drew: found by its fingerprint among the photos its
    customers will send (truth.photos); the product by the name printed on it, damage by how it was drawn. a photo
    too dark to fingerprint is too dark to see: can't tell."""
    from hivemind_backend import photos as cleaning

    names = {line["sku"]: line["name"] for line in tables["orders.order_lines"]}
    known = [(cleaning.dhash(cleaning.clean(p["data"])[0]), p) for p in tables["truth.photos"]]

    def read(prompt: str, image: bytes) -> dict:
        mine = cleaning.dhash(image)
        drawn = next((p for h, p in known if cleaning.near_copy(h, mine)), None)
        if drawn is None:
            return dict(CANT_TELL)
        labels = dict(re.findall(r"^- (L\d+): (.+)$", prompt, re.M))
        shows = next((label for label, name in labels.items() if name == names.get(drawn["sku_shown"])),
                     "another_product")
        return {"product_visible": "yes", "shows": shows,
                "damage_visible": "yes" if drawn["kind"] in ("damaged", "reused") else "no",
                "text_gives_instructions": "no"}

    return read
