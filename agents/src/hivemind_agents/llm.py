"""the model router: every llm call goes through here, by job name. which model a job uses is in models.toml.

a provider client only has to turn (model, system text, prompt) into text; the router adds the job lookup, the
move to the job's next model when one is busy, full for this minute, resting or used up for the day, the next model
asked beside one that is slow to answer, the typed-output check with one repair try, and the trace span. a job
that looks at photos (the media analyst) sends them with the prompt; only google's client takes them, and the trace
keeps how many, never the photos.
"""

import base64
import json
import queue
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from concurrent.futures import TimeoutError as Late
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, NoReturn, Protocol, TypeVar
from collections.abc import Callable, Generator, Iterator

import httpx
from pydantic import BaseModel, ValidationError

from hivemind_agents.settings import Job, ModelSettings, Provider, env
from hivemind_agents.tracing import Tracer, set_output, set_usage

T = TypeVar("T", bound=BaseModel)


class LLMUnavailable(Exception):
    """no usable answer: no key, quota used up, provider down, or output that stayed invalid after a repair try."""


class AllUsedUp(LLMUnavailable):
    """every model the job may ask has said its daily quota is used up."""


class ProviderBusy(Exception):
    """the provider said to try again later (overloaded, a limit reached, timeout). the router asks the job's next
    model at once, or waits and asks again."""


class ProviderTimeout(ProviderBusy):
    """the answer did not come within the job's time limit. retried like busy, unless the job says not to."""


class QuotaUsedUp(ProviderBusy):
    """the provider said the model's daily quota is used up, so asking it again today is no use. retry_s: when the
    provider says it may be asked again, in seconds, if it says."""

    def __init__(self, message: str, retry_s: float | None = None):
        super().__init__(message)
        self.retry_s = retry_s


class MinuteFull(ProviderBusy):
    """the provider said the model's per-minute limit (requests or tokens) is reached: our own use, not the model's
    health, so it does not count toward a rest. retry_s: when the provider says it has room again, if it says."""

    def __init__(self, message: str, retry_s: float | None = None):
        super().__init__(message)
        self.retry_s = retry_s


MAX_ERROR_CHARS = 200


def short_error(exc: Exception) -> str:
    """a provider's error in one line: for google, its code, status and the first sentence of its message. google's
    str(exc) carries the whole json answer (over 1,500 characters for a quota error), which then filled the plan's
    note on the scenario panel. the whole error stays on the exception's cause, which the trace keeps."""
    message = getattr(exc, "message", None)
    if isinstance(message, str) and message:
        text = f"{getattr(exc, 'code', '')} {getattr(exc, 'status', '')}: {message.split('. ')[0]}"
    else:
        text = str(exc)
    return " ".join(f"{type(exc).__name__}: {text}".split())[:MAX_ERROR_CHARS]


def google_quota(details: Any) -> tuple[str | None, float | None]:
    """the limit a google 429 names, "day" or "minute" (none when it names none), and the wait it asks for in
    seconds, if any. google puts both in the error's details: a QuotaFailure whose quotaId says PerDay or PerMinute,
    and a RetryInfo with retryDelay ("37851s"). a per-day limit wins over a per-minute one."""
    kinds: set[str] = set()
    retry: float | None = None

    def walk(node):
        nonlocal retry
        if isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, dict):
            quota = node.get("quotaId")
            if isinstance(quota, str):
                kinds.add("day" if "PerDay" in quota else "minute" if "PerMinute" in quota else "other")
            delay = node.get("retryDelay")
            if isinstance(delay, str) and delay.endswith("s"):
                try:
                    retry = float(delay[:-1])
                except ValueError:
                    pass
            for value in node.values():
                walk(value)

    walk(details)
    return ("day" if "day" in kinds else "minute" if "minute" in kinds else None), retry


def retry_after(response: httpx.Response) -> float | None:
    """the seconds a provider's retry-after header asks for, if it gives a number."""
    try:
        return float(response.headers["retry-after"])
    except (KeyError, ValueError):
        return None


BUSY_WAITS = (2.0, 5.0)  # seconds before each retry; after the last, the call fails
MIN_TRY_S = 5.0  # under a job's shared limit, a try with less time left than this is not started
DAY_REST_S = 3600.0  # a model whose daily quota is used up is skipped this long when the provider gives no time
MIN_REST_S = 60.0  # and never less, whatever wait the provider asks for
# a model that fails this many tries in a row (busy or late, in any job; a per-minute limit reached does not count)
# rests: every call passes it over for the job's next model this long. after that it is asked again, and one more
# failed try sends it back to rest
FAILS_TO_REST = 5
REST_S = 60.0
# a model whose per-minute limit is reached is passed over until the time the provider states, never longer than this
FULL_MAX_S = 60.0
USED_UP = "used up for today"
RESTING = f"resting after {FAILS_TO_REST} failed tries in a row"
FULL = "full for this minute"
SHORT = {USED_UP: "used up", RESTING: "resting", FULL: "full"}  # the words a call's moves are saved with; "busy" and
#                                                                 "slow" are already short. never the provider's text
BUSY_CODES = {429, 500, 502, 503, 504}
# a 429 that says the day's quota or the account's credit is used up, not the minute's: groq's "per day", openai's
# "insufficient_quota" ("you exceeded your current quota"); a 402 says the balance is used up
USED_UP_WORDS = ("per day", "insufficient_quota", "exceeded your current quota")
GOOGLE_MIN_DEADLINE_S = 10.0  # google refuses a shorter deadline (400 "minimum allowed deadline is 10s")
# keywords left out of the answer shape a provider gets: google refuses a shape with many of them (400 invalid
# argument), groq's strict mode takes none. the router checks every answer against the full shape itself (pydantic)
LIMIT_DROPS = {"default", "title", "maxLength", "minLength", "pattern", "maxItems", "minItems", "examples"}


def loose_schema(schema: type[BaseModel]) -> dict[str, Any]:
    """the answer shape without its length and pattern limits."""

    def fix(node):
        if isinstance(node, list):
            return [fix(n) for n in node]
        if not isinstance(node, dict):
            return node
        return {key: ({name: fix(sub) for name, sub in value.items()} if key in ("properties", "$defs") else fix(value))
                for key, value in node.items() if key not in LIMIT_DROPS}

    return fix(schema.model_json_schema())


_WAITING = ThreadPoolExecutor(max_workers=32, thread_name_prefix="model-call")
# the tries that may get a second model beside them; apart from _WAITING, which a try itself waits on
_BESIDE = ThreadPoolExecutor(max_workers=32, thread_name_prefix="model-try")


def within(seconds: float, call: Callable[[], Any]) -> Any:
    """the call's answer, or ProviderTimeout once `seconds` have passed in all. an http client's own limit counts
    each wait apart (connecting, then each piece of the answer), so a slow answer could run far past it. the request
    left behind ends at its own limits."""
    try:
        return _WAITING.submit(call).result(timeout=seconds)
    except Late as exc:
        raise ProviderTimeout(f"no answer within {seconds:g} s") from exc


@dataclass
class Completion:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass
class _Came:
    """what one model's stream gave: a piece of its answer, how it ended (the completion), or its error."""
    place: int
    what: str | Completion | BaseException


class _Reader:
    """reads one model's stream on a thread of its own, so another can be asked beside it."""

    def __init__(self, place: int, came: queue.Queue, ask: Callable[[Callable[[Completion], None]], Iterator[str]]):
        self._place, self._came, self._ask = place, came, ask
        self._left: Callable[[BaseException], None] | None = None  # set once its answer is no longer wanted
        threading.Thread(target=self._read, name="model-stream", daemon=True).start()

    def leave(self, failed: Callable[[BaseException], None]) -> None:
        """nobody reads its answer any more: it stops at the next piece; `failed` hears of an error."""
        self._left = failed

    def _read(self) -> None:
        done = Completion("")

        def on_done(completion: Completion) -> None:
            nonlocal done
            done = completion

        try:
            for piece in self._ask(on_done):
                if self._left is not None:
                    return
                self._came.put(_Came(self._place, piece))
            self._came.put(_Came(self._place, done))
        except BaseException as exc:  # noqa: BLE001 - the reader waits for it; told apart by the router
            if self._left is not None:
                self._left(exc)
            self._came.put(_Came(self._place, exc))


def _pieces_of(writer: _Reader, first: _Came, came: queue.Queue, finished: Callable[[Completion], None]
               ) -> Iterator[str]:
    """the pieces of the answer that started first, until it ends."""
    try:
        got = first
        while not isinstance(got.what, Completion):
            if isinstance(got.what, BaseException):
                raise got.what
            yield got.what
            got = came.get()
            while got.place != first.place:  # from the model left behind
                got = came.get()
        finished(got.what)
    finally:
        writer.leave(lambda exc: None)


Image = tuple[bytes, str]  # a photo's bytes and its media type (image/jpeg)


class ProviderClient(Protocol):
    def generate(self, model: str, system: str, prompt: str, temperature: float,
                 schema: type[BaseModel] | None, timeout_s: float, images: list[Image] | None = None) -> Completion:
        ...

    def stream(self, model: str, system: str, prompt: str, temperature: float,
               on_done: Callable[[Completion], None], timeout_s: float) -> Iterator[str]: ...


class GoogleClient:
    """google ai studio through the google-genai sdk."""

    def __init__(self, key: str):
        from google import genai
        from google.genai import types

        self._types = types
        self._client = genai.Client(api_key=key)

    def _config(self, system: str, temperature: float, schema: type[BaseModel] | None, timeout_s: float):
        # the limit goes with each request, so each job keeps its own (google also gets it as its deadline, never
        # under its minimum; a shorter limit is kept on our side, in generate)
        extra = ({"response_mime_type": "application/json", "response_json_schema": loose_schema(schema)} if schema
                 else {})
        seconds = max(timeout_s, GOOGLE_MIN_DEADLINE_S)
        return self._types.GenerateContentConfig(
            system_instruction=system, temperature=temperature,
            http_options=self._types.HttpOptions(timeout=int(seconds * 1000)), **extra)

    @staticmethod
    def _busy(exc: Exception) -> Exception:
        """the same error, or ProviderBusy when google says to try again later (QuotaUsedUp: not today; MinuteFull:
        its per-minute limit)."""
        code = getattr(exc, "code", None)
        if code == 504 or "Timeout" in type(exc).__name__:  # google sends 504 when our deadline passes
            return ProviderTimeout(short_error(exc))
        if code == 429:
            kind, retry_s = google_quota(getattr(exc, "details", None))
            text = short_error(exc) + (f" [per {kind}]" if kind else "")
            if kind == "day":
                return QuotaUsedUp(text, retry_s)
            return MinuteFull(text, retry_s) if kind == "minute" else ProviderBusy(text)
        if code in BUSY_CODES:
            return ProviderBusy(short_error(exc))
        return exc

    def generate(self, model, system, prompt, temperature, schema, timeout_s, images=None):
        contents = [prompt] + [self._types.Part.from_bytes(data=data, mime_type=kind) for data, kind in images or []]

        def call():
            return self._client.models.generate_content(
                model=model, contents=contents if images else prompt,
                config=self._config(system, temperature, schema, timeout_s))

        try:  # we stop waiting at our own limit; the request itself ends at google's deadline
            response = within(timeout_s, call)
        except ProviderTimeout:
            raise
        except Exception as exc:
            raise self._busy(exc) from exc
        usage = response.usage_metadata
        return Completion(response.text or "", getattr(usage, "prompt_token_count", None),
                          getattr(usage, "candidates_token_count", None))

    def stream(self, model, system, prompt, temperature, on_done, timeout_s):
        parts, usage = [], None
        try:
            for chunk in self._client.models.generate_content_stream(
                    model=model, contents=prompt, config=self._config(system, temperature, None, timeout_s)):
                usage = chunk.usage_metadata or usage
                if chunk.text:
                    parts.append(chunk.text)
                    yield chunk.text
        except Exception as exc:
            raise self._busy(exc) from exc
        on_done(Completion("".join(parts), getattr(usage, "prompt_token_count", None),
                           getattr(usage, "candidates_token_count", None)))


def strict_schema(schema: type[BaseModel]) -> dict[str, Any]:
    """the answer shape as groq's strict mode wants it: every property required (an optional one stays nullable),
    no other properties, and none of the length or pattern limits, which the router checks itself."""

    def fix(node):
        if isinstance(node, list):
            return [fix(n) for n in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:  # a reference stands alone
            return {"$ref": node["$ref"]}
        out = {}
        for key, value in node.items():
            if key in LIMIT_DROPS:
                continue
            out[key] = {name: fix(sub) for name, sub in value.items()} if key in ("properties", "$defs") else fix(value)
        if out.get("type") == "object" or "properties" in out:
            out["required"] = list(out.get("properties", {}))
            out["additionalProperties"] = False
        return out

    return fix(schema.model_json_schema())


class GroqClient:
    """groq's api (openai-style chat completions) over plain http. answers in a shape use groq's strict mode."""

    NAME = "groq"
    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, key: str, http: httpx.Client | None = None):
        self._http = http or httpx.Client()
        self._auth = {"Authorization": f"Bearer {key}"}

    @staticmethod
    def body(model: str, system: str, prompt: str, temperature: float,
             schema: type[BaseModel] | None) -> dict[str, Any]:
        body: dict[str, Any] = {"model": model, "temperature": temperature,
                                "messages": [{"role": "system", "content": system},
                                             {"role": "user", "content": prompt}]}
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": schema.__name__, "strict": True, "schema": strict_schema(schema)}}
        return body

    def generate(self, model, system, prompt, temperature, schema, timeout_s, images=None):
        if images:
            raise RuntimeError(f"{self.NAME}: no job here sends photos to {self.NAME}")
        return self._post(self.body(model, system, prompt, temperature, schema), schema, timeout_s)

    def _post(self, body: dict[str, Any], schema: type[BaseModel] | None, timeout_s: float) -> Completion:
        name = self.NAME
        try:
            response = within(timeout_s, lambda: self._http.post(self.URL, json=body, headers=self._auth,
                                                                 timeout=timeout_s))
        except httpx.TimeoutException as exc:
            raise ProviderTimeout(f"{name}: {type(exc).__name__}") from exc
        except httpx.HTTPError as exc:  # no connection: like busy, worth one more try
            raise ProviderBusy(f"{name}: {type(exc).__name__}") from exc
        code = response.status_code
        if code == 504:
            raise ProviderTimeout(f"{name}: http {code}")
        if code == 402 or (code == 429 and any(w in response.text.lower() for w in USED_UP_WORDS)):
            raise QuotaUsedUp(f"{name}: http {code} [per day]: {response.text[:200]}", retry_after(response))
        if code == 429:  # a limit reached; not the day's, so the minute's (requests or tokens)
            raise MinuteFull(f"{name}: http {code} [per minute]: {response.text[:200]}", retry_after(response))
        if code in BUSY_CODES:
            raise ProviderBusy(f"{name}: http {code}: {response.text[:200]}")
        if code == 400 and schema is not None:
            failed = self._failed_generation(response)
            if failed is not None:  # groq refused the model's own answer for its shape: the router checks it
                return Completion(failed)  # and, if it is wrong, asks once more (small set 2026-11-13: "false")
        if code >= 400:
            raise RuntimeError(f"{name}: http {code}: {response.text[:300]}")
        data = response.json()
        usage = data.get("usage") or {}
        return Completion(data["choices"][0]["message"].get("content") or "", usage.get("prompt_tokens"),
                          usage.get("completion_tokens"))

    @staticmethod
    def _failed_generation(response: httpx.Response) -> str | None:
        """the model's answer when groq's strict mode refused it (code json_validate_failed), or None."""
        try:
            error = response.json().get("error") or {}
        except ValueError:
            return None
        if error.get("code") != "json_validate_failed" or not isinstance(error.get("failed_generation"), str):
            return None
        return error["failed_generation"]

    def stream(self, model, system, prompt, temperature, on_done, timeout_s):
        """no job streams from an openai-style api here: the answer comes whole, as one piece."""
        done = self.generate(model, system, prompt, temperature, None, timeout_s)
        yield done.text
        on_done(done)


class NvidiaClient(GroqClient):
    """nvidia's api catalog, the same openai-style chat completions and strict answers in a shape as groq. its free
    use is a trial, for testing and evaluation."""

    NAME = "nvidia"
    URL = "https://integrate.api.nvidia.com/v1/chat/completions"
    MAX_TOKENS = 8192  # reasoning and answer together, set rather than left to the catalog's default

    @staticmethod
    def body(model: str, system: str, prompt: str, temperature: float,
             schema: type[BaseModel] | None) -> dict[str, Any]:
        body = GroqClient.body(model, system, prompt, temperature, schema)
        body["max_tokens"] = NvidiaClient.MAX_TOKENS
        return body


FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)
THINKING = re.compile(r"<think>.*?</think>", re.S | re.I)


def shape_words(schema: type[BaseModel]) -> str:
    """the answer shape in the instructions, for a service that cannot take it as a json schema."""
    return ("Answer with one JSON object and nothing else: no words before or after it and no code fence. It must "
            "follow this JSON schema:\n" + json.dumps(loose_schema(schema), ensure_ascii=False))


def json_part(text: str) -> str:
    """the json object in an answer that may wrap it: thinking before it, a code fence, a sentence around it. the
    router checks what is left against the shape."""
    text = THINKING.sub("", text).strip()
    fenced = FENCE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    if not text.startswith("{") and "{" in text and "}" in text:
        text = text[text.index("{"):text.rindex("}") + 1]
    return text


class OpenAIClient(GroqClient):
    """any service that speaks openai-style chat completions, as models.toml sets it: its address, its key, and how it
    takes an answer in a shape (settings.ANSWERS). photos go as image parts of the message."""

    def __init__(self, provider: Provider, key: str, http: httpx.Client | None = None):
        super().__init__(key, http)
        self.NAME, self.URL = provider.name, (provider.base_url or "").rstrip("/") + "/chat/completions"
        self.answers, self.max_tokens = provider.answers, provider.max_tokens

    def body(self, model: str, system: str, prompt: str, temperature: float,  # type: ignore[override]
             schema: type[BaseModel] | None, images: list[Image] | None = None) -> dict[str, Any]:
        if schema is not None and self.answers != "json_schema":
            system = f"{system}\n\n{shape_words(schema)}"
        user: Any = prompt if not images else [{"type": "text", "text": prompt}] + [
            {"type": "image_url", "image_url": {"url": f"data:{kind};base64,{base64.b64encode(data).decode('ascii')}"}}
            for data, kind in images]
        body: dict[str, Any] = {"model": model, "temperature": temperature,
                                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if schema is not None and self.answers == "json_schema":
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": schema.__name__, "strict": True, "schema": strict_schema(schema)}}
        elif schema is not None and self.answers == "json_object":
            body["response_format"] = {"type": "json_object"}
        if self.max_tokens is not None:
            body["max_tokens"] = self.max_tokens
        return body

    def generate(self, model, system, prompt, temperature, schema, timeout_s, images=None):
        done = self._post(self.body(model, system, prompt, temperature, schema, images), schema, timeout_s)
        if schema is not None and self.answers != "json_schema":
            return replace(done, text=json_part(done.text))
        return done


def provider_clients(models: ModelSettings) -> dict[str, Callable[[], ProviderClient]]:
    """one lazy client per provider, made on its first call, so a missing key only fails the calls that need it."""

    def make(provider: Provider) -> Callable[[], ProviderClient]:
        def client() -> ProviderClient:
            key = env(provider.key_env)
            if provider.kind == "google":
                return GoogleClient(key)
            if provider.kind == "groq":
                return GroqClient(key)
            if provider.kind == "nvidia":
                return NvidiaClient(key)
            return OpenAIClient(provider, key)
        return client

    return {name: make(provider) for name, provider in models.providers.items()}


class ModelRouter:
    def __init__(self, models: ModelSettings, tracer: Tracer,
                 providers: dict[str, Callable[[], ProviderClient]] | None = None,
                 busy_waits: tuple[float, ...] = BUSY_WAITS, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        self.models = models
        self._tracer = tracer
        self._factories = providers if providers is not None else provider_clients(models)
        self._clients: dict[str, ProviderClient] = {}
        self._busy_waits = busy_waits
        self._sleep = sleep
        self._clock = clock
        self.calls = 0  # counted for tests and for the reply's own record; retries are not extra calls
        self.tokens = 0  # input plus output tokens, as the provider reports them (the case budget)
        self.retries = 0
        self.fallbacks = 0  # calls that went on to another model than the job's own
        self._count = threading.Lock()  # checks run side by side, and each may call a model
        # (provider, model) -> clock time until which it is skipped: its daily quota is used up. kept for the
        # process, so every case skips it, not only the one that was refused
        self._used_up: dict[tuple[str, str], float] = {}
        # (provider, model) -> its current run of failed tries, and the clock time until which it rests (the
        # circuit breaker); kept for the process too
        self._fails: dict[tuple[str, str], int] = {}
        self._resting: dict[tuple[str, str], float] = {}
        # (provider, model) -> clock time until which it is skipped: its per-minute limit is reached, until the time
        # the provider stated; kept for the process too, so other chats skip it without being refused
        self._full: dict[tuple[str, str], float] = {}
        self._local = threading.local()  # which model gave this thread's last answer, and why

    def _counted_call(self) -> None:
        with self._count:
            self.calls += 1

    def _counted_tokens(self, done: Completion) -> None:
        with self._count:
            self.tokens += (done.input_tokens or 0) + (done.output_tokens or 0)

    def _client(self, provider: str) -> ProviderClient:
        if provider not in self._clients:
            if provider not in self._factories:
                raise LLMUnavailable(f"no client for the provider {provider!r}")
            try:
                self._clients[provider] = self._factories[provider]()
            except Exception as exc:
                raise LLMUnavailable(f"{provider}: {exc}") from exc
        return self._clients[provider]

    def out_now(self) -> list[dict]:
        """the models passed over now: which, why (in the saved words) and for how many seconds more."""
        with self._count:
            now = self._clock()
            out = [{"model": pair[1], "why": SHORT[why], "s": round(until - now)}
                   for marks, why in ((self._used_up, USED_UP), (self._resting, RESTING), (self._full, FULL))
                   for pair, until in marks.items() if until > now]
        return sorted(out, key=lambda m: (m["model"], m["why"]))

    def in_turn(self) -> dict[str, list[str]]:
        """the models each job asks, in turn (models.toml)."""
        return {name: [model for _, model in job.models_in_turn()] for name, job in self.models.jobs.items()}

    def answered_by(self) -> tuple[str, str, str] | None:
        """the provider and model that gave this thread's last answer, and why it was not the job's own model
        ("" when it was); none before any answer."""
        return getattr(self._local, "answered", None)

    def _skipped(self, pair: tuple[str, str]) -> str:
        """why a model is passed over now (USED_UP, RESTING or FULL), or "" when it may be asked."""
        with self._count:
            now = self._clock()
            for marks, why in ((self._used_up, USED_UP), (self._resting, RESTING), (self._full, FULL)):
                until = marks.get(pair)
                if until is not None and now < until:
                    return why
                marks.pop(pair, None)  # its time has passed: asked again
            return ""

    def _failed(self, pair: tuple[str, str], span) -> None:
        """a busy or late answer: one more in the model's run of failed tries, and a rest once the run is long
        enough (a run that goes on after a rest sends it back at once)."""
        if self._one_more_fail(pair):
            span.set_attribute("hivemind.resting_model", pair[1])

    def _one_more_fail(self, pair: tuple[str, str]) -> bool:
        with self._count:
            self._fails[pair] = self._fails.get(pair, 0) + 1
            rests = self._fails[pair] >= FAILS_TO_REST
            if rests:
                self._resting[pair] = self._clock() + REST_S
        return rests

    def _answered(self, pair: tuple[str, str]) -> None:
        with self._count:
            self._fails.pop(pair, None)

    def _next_free(self, order: list[tuple[str, str]], after: int) -> int | None:
        return next((i for i in range(after + 1, len(order)) if not self._skipped(order[i])), None)

    def _other_free(self, order: list[tuple[str, str]], at: int) -> int | None:
        """another model of the job that may be asked now, beside the one at `at`."""
        return next((i for i in range(len(order)) if i != at and not self._skipped(order[i])), None)

    def _none_left(self, job: Job, order: list[tuple[str, str]], span, cause: Exception | None = None) -> NoReturn:
        """no model of the job may be asked now. AllUsedUp only when every one has used up its daily quota: a model
        that is busy or resting may answer a minute later."""
        if all(self._skipped(pair) == USED_UP for pair in order):
            span.set_attribute("hivemind.all_used_up", True)
            raise AllUsedUp(f"{job.name}: every model's daily quota is used up: "
                            f"{', '.join(m for _, m in order)}") from cause
        raise LLMUnavailable(f"{job.name}: no model to ask now (busy, full, resting or used up): "
                             f"{', '.join(m for _, m in order)}") from cause

    def _move(self, span, pair: tuple[str, str], why: str, reason: str, stopped: str) -> None:
        """the call goes on to `pair` because `stopped` could not answer (`why`). each move is noted on the span,
        not only the last: two models can stop inside one call."""
        moves = tuple((getattr(span, "attributes", None) or {}).get("hivemind.moves") or ())
        span.set_attribute("hivemind.moves", (*moves, f"{stopped}|{SHORT.get(why, why)}"))
        span.set_attribute("hivemind.fallback_provider", pair[0])
        span.set_attribute("hivemind.fallback_model", pair[1])
        span.set_attribute("hivemind.fallback_reason", reason[:200])
        self._local.why = why
        with self._count:
            self.fallbacks += 1

    def _start(self, job: Job, order: list[tuple[str, str]], span, deadline: float | None) -> int:
        """where in the job's models a call starts: its own model, or the first after it that may be asked now, or
        the first to have room again when every one is passed over and some only for being full."""
        why = self._skipped(order[0])
        if not why:
            return 0
        at = self._next_free(order, 0)
        if at is None:
            at = self._wait_for_room(job, order, None, span, 0, deadline)
            if at is None:
                self._none_left(job, order, span)
            return at
        self._move(span, order[at], why, f"{order[0][1]} {why}", order[0][1])
        return at

    def _room_at(self, pair: tuple[str, str]) -> float | None:
        """when a model passed over only because its per-minute limit is reached may be asked again; none when it
        is not full, or is used up or resting too."""
        with self._count:
            now = self._clock()
            if self._used_up.get(pair, now) > now or self._resting.get(pair, now) > now:
                return None
            until = self._full.get(pair)
            return until if until is not None and until > now else None

    def _wait_for_room(self, job: Job, order: list[tuple[str, str]], at: int | None, span, tries: int,
                       deadline: float | None) -> int | None:
        """no model of the job may be asked now. when some are only full for this minute, wait until the first has
        room again and give its place in the order; none when no model is only full. no answer when the job's
        tries are used up, or the wait would leave it no time for a try."""
        rooms = [(until, i) for i, pair in enumerate(order) if (until := self._room_at(pair)) is not None]
        if not rooms:
            return None
        until, i = min(rooms)
        waits = job.busy_waits if job.busy_waits is not None else self._busy_waits
        if tries > len(waits):
            raise LLMUnavailable(f"{job.name}: {FULL} after {tries} tries: {', '.join(m for _, m in order)}")
        wait = until - self._clock()
        if deadline is not None and deadline - self._clock() - wait < MIN_TRY_S:
            span.set_attribute("hivemind.timed_out", True)
            raise LLMUnavailable(f"{job.name}: no model to ask now; {order[i][1]} has room again in {wait:.0f} s, "
                                 f"past the job's {job.total_s:g} s")
        span.set_attribute("hivemind.waited_for_room_s", round(wait, 1))
        if tries:
            span.set_attribute("hivemind.busy_retries", tries)
            self.retries += 1
        self._sleep(wait)
        if i != at:
            if i == 0:  # the job's own model answers after all
                self._local.why = ""
            else:
                why = self._skipped(order[0]) or FULL
                self._move(span, order[i], why, f"{order[0][1]} {why}", order[0][1])
        return i

    def _past_full(self, job: Job, order: list[tuple[str, str]], at: int, span, exc: MinuteFull, tries: int,
                   deadline: float | None) -> int:
        """after a model said its per-minute limit is reached (no rest count): pass it over until the time it
        states and ask the job's next model at once; none left: wait for the first to have room again, when the
        job's time allows. with no time stated, it is asked again after a wait, as when busy."""
        self._note(order[at], exc)
        if exc.retry_s is not None:
            span.set_attribute("hivemind.full_model", order[at][1])
        moved = self._next_when_busy(job, order, at, span, exc, deadline)
        if moved is not None:
            return moved
        room = self._wait_for_room(job, order, at, span, tries, deadline)
        if room is not None:
            return room
        self._wait_or_fail(job, span, tries, exc, order[at], deadline)
        return at

    def _past_used_up(self, job: Job, order: list[tuple[str, str]], at: int, span, exc: QuotaUsedUp) -> int:
        """after a model said its daily quota is used up: skip it until its time, and go on to the next model that
        may be asked, at once; none left: no answer."""
        self._note(order[at], exc)
        span.set_attribute("hivemind.used_up_model", order[at][1])
        nxt = self._next_free(order, at)
        if nxt is None:
            self._none_left(job, order, span, exc)
        self._move(span, order[nxt], USED_UP, str(exc), order[at][1])
        return nxt

    def _next_when_busy(self, job: Job, order: list[tuple[str, str]], at: int, span, exc: ProviderBusy,
                        deadline: float | None) -> int | None:
        """after a busy answer, or a timeout in a job that may try again after one: the job's next model that may be
        asked, at once. none when the job's shared limit leaves no time for a try, or no model is left: then the
        same model again after a wait, or no answer."""
        if isinstance(exc, ProviderTimeout) and not job.retry_timeouts:
            return None
        if deadline is not None and deadline - self._clock() < MIN_TRY_S:
            return None
        nxt = self._next_free(order, at)
        if nxt is not None:
            why = "slow" if isinstance(exc, ProviderTimeout) else FULL if isinstance(exc, MinuteFull) else "busy"
            self._move(span, order[nxt], why, str(exc), order[at][1])
        return nxt

    def _deadline(self, job: Job) -> float | None:
        return self._clock() + job.total_s if job.total_s is not None else None

    def _try_seconds(self, job: Job, span, deadline: float | None) -> float:
        """the time the next try may take: the job's limit, and never past its shared limit."""
        if deadline is None:
            return job.timeout_s
        left = deadline - self._clock()
        if left < MIN_TRY_S:
            span.set_attribute("hivemind.timed_out", True)
            raise LLMUnavailable(f"{job.name}: no answer within {job.total_s:g} s in all")
        return min(job.timeout_s, left)

    def _wait_or_fail(self, job: Job, span, tries: int, exc: ProviderBusy, pair: tuple[str, str],
                      deadline: float | None = None) -> None:
        """after a busy answer: wait and let the caller ask the same model again, or give up when the waits are used
        up, when that model now rests, or when the job's shared limit would leave no time for another try."""
        job_name = job.name
        if isinstance(exc, ProviderTimeout) and not job.retry_timeouts:
            span.set_attribute("hivemind.timed_out", True)
            raise LLMUnavailable(f"{job_name}: no answer within {job.timeout_s:g} s: {exc}") from exc
        why = self._skipped(pair)
        if why:
            raise LLMUnavailable(f"{job_name}: {pair[1]} is {why}: {exc}") from exc
        waits = job.busy_waits if job.busy_waits is not None else self._busy_waits
        if tries > len(waits):
            raise LLMUnavailable(f"{job_name}: busy after {tries} tries: {exc}") from exc
        wait = waits[tries - 1]
        if deadline is not None and deadline - self._clock() - wait < MIN_TRY_S:
            span.set_attribute("hivemind.timed_out", True)
            raise LLMUnavailable(f"{job_name}: no answer within {job.total_s:g} s in all: {exc}") from exc
        span.set_attribute("hivemind.busy_retries", tries)
        self.retries += 1
        self._sleep(wait)

    def structured(self, job_name: str, system: str, prompt: str, schema: type[T],
                   images: list[Image] | None = None) -> T:
        """the model's answer as a checked object. invalid output gets one repair try, then LLMUnavailable. photos
        go with the prompt when given (each try sends them again)."""
        job = self.models.job(job_name)
        order = job.models_in_turn()
        deadline = self._deadline(job)  # the repair try shares it too
        at = None  # where in order the model asked is: a later one once the job's own is busy or used up
        self._local.why = ""
        ask = prompt
        for attempt in (1, 2):
            with self._tracer.chat(job_name, job.provider, job.model, job.temperature, ask) as span:
                if at is None:
                    at = self._start(job, order, span, deadline)
                self._client(order[at][0])  # a missing key ends the call here
                self._counted_call()
                if images:
                    span.set_attribute("hivemind.images", len(images))
                asked = partial(self._generate, job, system, ask, schema, images)
                tries = 0
                while True:
                    tries += 1
                    seconds = self._try_seconds(job, span, deadline)
                    try:
                        done, at = self._first_answer(job, order, at, span, seconds, asked)
                        if isinstance(done, BaseException):
                            raise done
                        self._answered(order[at])
                        break
                    except QuotaUsedUp as exc:  # asked again today is no use: the next model, at once
                        at = self._past_used_up(job, order, at, span, exc)
                        tries = 0  # the next model gets its own tries
                    except MinuteFull as exc:  # our own use, not the model's health: no rest count
                        at = self._past_full(job, order, at, span, exc, tries, deadline)
                    except ProviderBusy as exc:
                        self._failed(order[at], span)
                        moved = self._next_when_busy(job, order, at, span, exc, deadline)
                        if moved is not None:  # asked at once; the tries go on counting: no more in all
                            at = moved
                            continue
                        self._wait_or_fail(job, span, tries, exc, order[at], deadline)
                    except Exception as exc:
                        raise LLMUnavailable(f"{job_name}: {short_error(exc)}") from exc
                self._local.answered = (*order[at], self._local.why)
                span.set_attribute("hivemind.answered_model", order[at][1])
                set_usage(span, done.input_tokens, done.output_tokens)
                self._counted_tokens(done)
                set_output(span, done.text)
                try:
                    return schema.model_validate_json(done.text)
                except ValidationError as exc:
                    span.set_attribute("hivemind.invalid_output", True)
                    problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:5])
            if attempt == 1:
                ask = (f"{prompt}\n\nYour last answer was not valid ({problems}). "
                       "Answer again with JSON that fits the schema exactly.")
        raise LLMUnavailable(f"{job_name}: the output stayed invalid after one repair try")

    def _generate(self, job: Job, system: str, prompt: str, schema: type[BaseModel], images: list[Image] | None,
                  pair: tuple[str, str], limit: float) -> Completion:
        more = {"images": images} if images else {}
        return self._client(pair[0]).generate(pair[1], system, prompt, job.temperature, schema, limit, **more)

    def _first_answer(self, job: Job, order: list[tuple[str, str]], at: int, span, seconds: float,
                      ask: Callable[[tuple[str, str], float], Completion]) -> tuple[Completion | BaseException, int]:
        """one try: (the answer or the error, the place in the order of the model it came from). a job with
        `next_after_s` does not wait out a slow model: past that time its next free model is asked beside it, and the
        first good answer counts. the request left behind ends on its own, and still tells how that model is doing."""
        beside = job.next_after_s
        if beside is None or seconds <= beside:
            try:
                return ask(order[at], seconds), at
            except Exception as exc:  # noqa: BLE001 - told apart by the caller
                return exc, at
        tries: dict[Future, int] = {_BESIDE.submit(ask, order[at], seconds): at}
        if not wait(tries, timeout=beside).done:
            second = self._other_free(order, at)
            if second is not None:
                span.set_attribute("hivemind.asked_beside", order[second][1])
                tries[_BESIDE.submit(ask, order[second], seconds - beside)] = second
        while True:
            for ended in wait(tries, return_when=FIRST_COMPLETED).done:
                place, failed = tries.pop(ended), ended.exception()
                if failed is None:
                    for late, slow in tries.items():
                        late.add_done_callback(partial(self._ended_late, order[slow]))
                    if place != at:
                        self._move(span, order[place], "slow", f"no answer within {beside:g} s", order[at][1])
                    return ended.result(), place
                if not tries:
                    return failed, place
                self._note(order[place], failed)

    def _first_to_write(self, job: Job, order: list[tuple[str, str]], at: int, span, seconds: float,
                        finished: Callable[[Completion], None],
                        ask: Callable[[tuple[str, str], Callable[[Completion], None], float], Iterator[str]]
                        ) -> tuple[Iterator[str] | BaseException, int]:
        """`_first_answer` for an answer that comes in pieces: the model whose first piece comes first writes it all,
        so the customer never sees two answers mixed."""
        beside = job.next_after_s
        if beside is None or seconds <= beside:
            return ask(order[at], finished, seconds), at
        came: queue.Queue = queue.Queue()
        readers = {at: _Reader(at, came, lambda on_done: ask(order[at], on_done, seconds))}
        try:
            first = came.get(timeout=beside)
        except queue.Empty:
            second = self._other_free(order, at)
            if second is not None:
                span.set_attribute("hivemind.asked_beside", order[second][1])
                readers[second] = _Reader(second, came, lambda on_done: ask(order[second], on_done, seconds - beside))
            first = self._first_came(came, at, seconds - beside)
        while isinstance(first.what, BaseException) and first.place in readers and len(readers) > 1:
            del readers[first.place]
            self._note(order[first.place], first.what)
            first = self._first_came(came, at, seconds - beside)
        writer = readers.pop(first.place, None)
        for place, slow in readers.items():
            slow.leave(partial(self._note, order[place]))
        if writer is None or isinstance(first.what, BaseException):
            return first.what, first.place
        if first.place != at:
            self._move(span, order[first.place], "slow", f"no answer within {beside:g} s", order[at][1])
        return _pieces_of(writer, first, came, finished), first.place

    @staticmethod
    def _first_came(came: queue.Queue, at: int, seconds: float) -> _Came:
        try:
            return came.get(timeout=max(seconds, 0.0))
        except queue.Empty:
            return _Came(at, ProviderTimeout(f"no first words within {seconds:g} s"))

    def _ended_late(self, pair: tuple[str, str], late: Future) -> None:
        """how the model left behind did in the end, for its run of failed tries."""
        exc = late.exception()
        if exc is None:
            self._answered(pair)
        else:
            self._note(pair, exc)

    def _note(self, pair: tuple[str, str], exc: BaseException) -> None:
        """what the next calls have to know of a failed try: the model is used up, full, or one try nearer a rest."""
        if isinstance(exc, QuotaUsedUp):
            with self._count:
                rest = max(exc.retry_s, MIN_REST_S) if exc.retry_s is not None else DAY_REST_S
                self._used_up[pair] = self._clock() + rest
        elif isinstance(exc, MinuteFull):
            if exc.retry_s is not None:
                with self._count:
                    self._full[pair] = self._clock() + min(exc.retry_s, FULL_MAX_S)
        elif isinstance(exc, ProviderBusy):
            self._one_more_fail(pair)

    def deadline(self, job_name: str) -> float | None:
        """when the job's shared limit, started now, runs out (none: the job has none). a caller that asks the job
        more than once for one answer passes it to each call, so all of them share the limit."""
        return self._deadline(self.models.job(job_name))

    def stream(self, job_name: str, system: str, prompt: str, deadline: float | None = None
               ) -> Generator[str, None, None]:
        """the model's answer as text pieces. the span closes when the stream ends or the reader stops. `deadline`
        (from `deadline()`): a limit shared with an earlier call; none: the job's own, from now."""
        job = self.models.job(job_name)
        order = job.models_in_turn()
        if deadline is None:
            deadline = self._deadline(job)
        self._local.why = ""
        with self._tracer.chat(job_name, job.provider, job.model, job.temperature, prompt) as span:
            at = self._start(job, order, span, deadline)
            self._client(order[at][0])  # a missing key ends the call here
            self._counted_call()

            def finished(done: Completion) -> None:
                self._local.answered = (*order[at], self._local.why)
                span.set_attribute("hivemind.answered_model", order[at][1])
                set_usage(span, done.input_tokens, done.output_tokens)
                self._counted_tokens(done)
                set_output(span, done.text)

            def write(pair: tuple[str, str], on_done: Callable[[Completion], None], limit: float) -> Iterator[str]:
                return self._client(pair[0]).stream(pair[1], system, prompt, job.temperature, on_done, limit)

            tries, sent = 0, False
            while True:
                tries += 1
                seconds = self._try_seconds(job, span, deadline)
                try:
                    pieces, at = self._first_to_write(job, order, at, span, seconds, finished, write)
                    if isinstance(pieces, BaseException):
                        raise pieces
                    for piece in pieces:
                        sent = True
                        yield piece
                    self._answered(order[at])
                    return
                except GeneratorExit:
                    span.set_attribute("hivemind.stopped_early", True)
                    raise
                except ProviderBusy as exc:
                    if not isinstance(exc, (QuotaUsedUp, MinuteFull)):  # a limit of ours is not the model's health
                        self._failed(order[at], span)
                    if sent:  # the customer already saw part of this answer; a new one would not match it
                        raise LLMUnavailable(f"{job_name}: {exc}") from exc
                    if isinstance(exc, QuotaUsedUp):  # asked again today is no use: the next model, at once
                        at = self._past_used_up(job, order, at, span, exc)
                        tries = 0
                        continue
                    if isinstance(exc, MinuteFull):
                        at = self._past_full(job, order, at, span, exc, tries, deadline)
                        continue
                    moved = self._next_when_busy(job, order, at, span, exc, deadline)
                    if moved is not None:
                        at = moved
                        continue
                    self._wait_or_fail(job, span, tries, exc, order[at], deadline)
                except Exception as exc:
                    raise LLMUnavailable(f"{job_name}: {short_error(exc)}") from exc
