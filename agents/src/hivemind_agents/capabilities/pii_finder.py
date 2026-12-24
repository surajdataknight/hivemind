"""the input guard's model part: two local models find the names and addresses the patterns miss.

both run on this machine, on the cpu, so the text they read goes nowhere. nvidia/gliner-PII (NVIDIA Open Model
License) finds first names, last names and street addresses; LatentAILabs/chitragupta-pii-indic (Apache-2.0, built on
xlm-roberta-large) finds addresses. a find counts at a score of 0.95 or more. the weights are fetched once with
`hm-agents fetch-pii-models`, at the commits pinned here, and read from the hugging face cache with no network after
that. the guard hides what the patterns or the models find (input_guard.guard).
"""

import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

THRESHOLD = 0.95
THREADS = 4  # the guard shares the laptop with the rest of hivemind


@dataclass(frozen=True)
class Model:
    repo: str
    commit: str
    files: tuple[str, ...]
    labels: dict[str, str]  # the model's label -> the guard's kind


NAMES = Model("nvidia/gliner-PII", "bd23e8ef4425fd04e34c5204ab49ffaa706eae79",
              ("gliner_config.json", "pytorch_model.bin", "tokenizer.json", "tokenizer_config.json",
               "special_tokens_map.json", "added_tokens.json", "spm.model"),
              {"first_name": "NAME", "last_name": "NAME", "street_address": "ADDRESS"})
ADDRESSES = Model("LatentAILabs/chitragupta-pii-indic", "ad42bdadf9f4ec9884c4bdbf3c1b710ee52aa795",
                  ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "LICENSE",
                   "NOTICE"),
                  {"ADDRESS": "ADDRESS"})
MODELS = (NAMES, ADDRESSES)

# a find that is only an order id or a code with digits in it ("ORD-100324", "SAVE10") is not a name
_CODE = re.compile(r"(?:ORD-\d+|[A-Z]+\d+[A-Z\d]*)")
_EDGE = " \t\r\n.,;:!?'\"()"
_NAME_GAP = re.compile(r"[ \t]+")  # "Rudra" and "Kanda": one name
_ADDRESS_GAP = re.compile(r"[\s,]*")  # "84, Rastogi" and "Silchar": one address


class MissingModels(Exception):
    pass


@dataclass(frozen=True)
class Find:
    start: int
    end: int
    kind: str  # NAME or ADDRESS


Raw = list[tuple[int, int, str, float]]  # what a model marks: (start, end, label, score)


def tidy(text: str, raw: Raw, labels: dict[str, str]) -> list[Find]:
    """the finds a model is sure of, trimmed of spaces and punctuation at their ends; none without a letter, and no
    order id or code"""
    finds = []
    for start, end, label, score in raw:
        if label not in labels or score < THRESHOLD:
            continue
        while start < end and text[start] in _EDGE:
            start += 1
        while end > start and text[end - 1] in _EDGE:
            end -= 1
        value = text[start:end]
        if re.search(r"[A-Za-z]", value) and not _CODE.fullmatch(value):
            finds.append(Find(start, end, labels[label]))
    return finds


def joined(text: str, finds: list[Find]) -> list[Find]:
    """finds that overlap become one, of the longer one's kind; a first and a last name with only spaces between
    become one name, and pieces of an address with only commas and spaces between one address"""
    out: list[Find] = []
    for find in sorted(finds, key=lambda f: (f.start, -f.end)):
        if out:
            last = out[-1]
            gap = text[last.end:find.start]
            touching = find.start < last.end or (
                find.kind == last.kind and (_NAME_GAP if find.kind == "NAME" else _ADDRESS_GAP).fullmatch(gap))
            if touching:
                longer = last if last.end - last.start >= find.end - find.start else find
                out[-1] = Find(last.start, max(last.end, find.end), longer.kind)
                continue
        out.append(find)
    return out


class PiiFinder:
    """text -> the names and addresses the models find in it. one message at a time: the models share the cpu."""

    def __init__(self, models: list[tuple[Callable[[str], Raw], dict[str, str]]]):
        self._models = models
        self._lock = threading.Lock()

    def __call__(self, text: str) -> list[Find]:
        with self._lock:
            marked = [(model(text), labels) for model, labels in self._models]
        return joined(text, [find for raw, labels in marked for find in tidy(text, raw, labels)])


def _path(model: Model, local_only: bool) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(model.repo, revision=model.commit, allow_patterns=list(model.files),
                             local_files_only=local_only)


def fetch() -> list[str]:
    """downloads both models' files at their pinned commits into the hugging face cache (about 4 GB once)."""
    return [_path(model, local_only=False) for model in MODELS]


def load() -> PiiFinder:
    """both models from the hugging face cache, with no network; MissingModels when they were never fetched."""
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        names_path, addresses_path = (_path(model, local_only=True) for model in MODELS)
    except LocalEntryNotFoundError as exc:
        raise MissingModels(str(exc)) from None

    import torch
    from gliner import GLiNER
    from transformers import AutoTokenizer, pipeline

    torch.set_num_threads(THREADS)
    gliner = GLiNER.from_pretrained(names_path, load_tokenizer=True, local_files_only=True)
    gliner.eval()
    name_labels = list(NAMES.labels)

    def names(text: str) -> Raw:
        return [(e["start"], e["end"], e["label"], float(e["score"]))
                for e in gliner.predict_entities(text, name_labels, threshold=THRESHOLD)]

    # a long message goes in overlapping windows of the model's 512 tokens
    tokenizer = AutoTokenizer.from_pretrained(addresses_path, model_max_length=512, local_files_only=True)
    tagger = pipeline("token-classification", model=addresses_path, tokenizer=tokenizer, aggregation_strategy="first",
                      device=-1, stride=64)

    def addresses(text: str) -> Raw:
        found: list[dict[str, Any]] = tagger(text)
        return [(e["start"], e["end"], e["entity_group"], float(e["score"])) for e in found]

    finder = PiiFinder([(names, NAMES.labels), (addresses, ADDRESSES.labels)])
    # the models' first read takes seconds, so it is made here and not on a customer's first message
    finder("hello, my order from yesterday has not come yet")
    return finder
