"""the model router's waits and retries when the provider is busy, with a fake provider and no network."""

import pytest
from pydantic import BaseModel

from hivemind_agents import settings, tracing
from hivemind_agents.llm import (BUSY_WAITS, DAY_REST_S, FAILS_TO_REST, FULL, FULL_MAX_S, MIN_REST_S, REST_S, RESTING,
                                 AllUsedUp, Completion, GoogleClient, LLMUnavailable, MinuteFull, ModelRouter,
                                 ProviderBusy, ProviderTimeout, QuotaUsedUp)

# the case lead's model and its fallback when busy, as models.toml names them
LEAD = settings.load_models().job("case_lead").model
FALLBACK = settings.load_models().job("case_lead").fallback
CUSTOMER = "nvidia/nemotron-3-ultra-550b-a55b"
CUSTOMER_BACKUP = "openai/gpt-oss-20b"


class Answer(BaseModel):
    ok: bool


class Flaky:
    """fails with the queued errors first, then answers."""

    def __init__(self, *errors, pieces=("Hello. ", "Bye.")):
        self.errors = list(errors)
        self.pieces = pieces
        self.requests = 0
        self.timeouts = []
        self.models = []

    def generate(self, model, system, prompt, temperature, schema, timeout_s=None):
        self.requests += 1
        self.timeouts.append(timeout_s)
        self.models.append(model)
        if self.errors:
            raise self.errors.pop(0)
        return Completion('{"ok": true}')

    def stream(self, model, system, prompt, temperature, on_done, timeout_s=None):
        self.requests += 1
        self.models.append(model)
        for i, piece in enumerate(self.pieces):
            if self.errors and (i > 0 or not getattr(self.errors[0], "after_first_piece", False)):
                raise self.errors.pop(0)
            yield piece
        on_done(Completion("".join(self.pieces)))


def router(provider):
    waits = []
    r = ModelRouter(settings.load_models(), tracing.Tracer(tracing.make_provider(None)),
                    {"google": lambda: provider, "groq": lambda: provider, "nvidia": lambda: provider},
                    sleep=waits.append)
    return r, waits


def busy(after_first_piece=False):
    exc = ProviderBusy("ServerError: 503 UNAVAILABLE")
    exc.after_first_piece = after_first_piece
    return exc


def test_a_busy_model_sends_the_call_to_the_jobs_next_model_at_once():
    provider = Flaky(busy())
    r, waits = router(provider)
    assert r.structured("intake", "s", "p", Answer).ok
    assert (provider.models, waits, r.calls, r.retries, r.fallbacks) == (LITE, [], 1, 0, 1)
    assert r.answered_by() == ("google", LITE[1], "busy")


def test_the_last_model_busy_is_asked_again_after_a_wait():
    provider = Flaky(busy(), busy())
    r, waits = router(provider)
    assert r.structured("intake", "s", "p", Answer).ok
    # the tries go on counting after the move: 3 in all, as with one model
    assert (provider.models, waits, r.calls, r.retries) == ([LITE[0], LITE[1], LITE[1]], [BUSY_WAITS[1]], 1, 1)


def test_still_busy_after_three_tries_means_no_answer():
    provider = Flaky(busy(), busy(), busy())
    r, waits = router(provider)
    with pytest.raises(LLMUnavailable, match="busy after 3 tries"):
        r.structured("intake", "s", "p", Answer)
    assert (provider.models, waits) == ([LITE[0], LITE[1], LITE[1]], [BUSY_WAITS[1]])


def test_a_job_with_its_own_waits_waits_those():
    provider = Flaky(busy(), busy(), busy())
    r, waits = router(provider)
    assert r.structured("baseline_agent", "s", "p", Answer).ok
    assert waits == [10, 30, 60]


def test_a_busy_customer_goes_to_its_backup_at_once_then_waits_its_own_waits():
    provider = Flaky(busy(), busy(), busy(), busy())
    r, waits = router(provider)
    assert r.structured("simulated_customer", "s", "p", Answer).ok
    assert (provider.models, waits) == ([CUSTOMER] + [CUSTOMER_BACKUP] * 4, [15, 30, 60])


def test_other_errors_are_not_retried():
    provider = Flaky(ValueError("bad key"))
    r, waits = router(provider)
    with pytest.raises(LLMUnavailable, match="bad key"):
        r.structured("intake", "s", "p", Answer)
    assert (provider.requests, waits) == (1, [])


def test_a_stream_busy_before_its_first_piece_goes_to_the_next_model_at_once():
    provider = Flaky(busy())
    r, waits = router(provider)
    assert "".join(r.stream("communicator", "s", "p")) == "Hello. Bye."
    assert (provider.models, waits) == (LITE, [])


def test_a_stream_busy_after_its_first_piece_is_not_asked_again():
    provider = Flaky(busy(after_first_piece=True))
    r, waits = router(provider)
    got = []
    with pytest.raises(LLMUnavailable):
        for piece in r.stream("communicator", "s", "p"):
            got.append(piece)
    assert (got, provider.requests, waits) == (["Hello. "], 1, [])


class Coded(Exception):
    def __init__(self, code):
        super().__init__(f"{code} error")
        self.code = code


class ReadTimeout(Exception):
    pass


@pytest.mark.parametrize("exc, is_busy", [
    (Coded(503), True), (Coded(429), True), (Coded(500), True), (ReadTimeout("slow"), True),
    (Coded(400), False), (Coded(403), False), (Coded(404), False), (ValueError("x"), False),
])
def test_which_google_errors_count_as_busy(exc, is_busy):
    assert isinstance(GoogleClient._busy(exc), ProviderBusy) == is_busy


@pytest.mark.parametrize("exc, is_timeout", [
    (Coded(504), True), (ReadTimeout("slow"), True), (Coded(503), False), (Coded(429), False),
])
def test_which_google_errors_count_as_a_timeout(exc, is_timeout):
    assert isinstance(GoogleClient._busy(exc), ProviderTimeout) == is_timeout


def google_error(kind, code, status, message):
    from google.genai import errors

    details = {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaValue": "20"}]}
    return getattr(errors, kind)(code, {"error": {"code": code, "message": message, "status": status,
                                                  "details": [details]}})


@pytest.mark.parametrize("exc, short", [
    (google_error("ClientError", 429, "RESOURCE_EXHAUSTED",
                  "You exceeded your current quota, please check your plan and billing details. For more information "
                  "on this error, head to: https://example.invalid/rate-limits. \n* Quota exceeded for metric: x, "
                  "limit: 20"),
     "ClientError: 429 RESOURCE_EXHAUSTED: You exceeded your current quota, please check your plan and billing "
     "details"),
    (google_error("ServerError", 503, "UNAVAILABLE", "This model is currently experiencing high demand. Spikes in "
                  "demand are usually temporary. Please try again later."),
     "ServerError: 503 UNAVAILABLE: This model is currently experiencing high demand"),
    (google_error("ServerError", 504, "DEADLINE_EXCEEDED", "Deadline expired before operation could complete."),
     "ServerError: 504 DEADLINE_EXCEEDED: Deadline expired before operation could complete."),
])
def test_a_google_error_becomes_one_short_line(exc, short):
    assert len(str(exc)) > len(short)  # google's own text carries the whole json answer
    assert str(GoogleClient._busy(exc)) == short


def test_a_refused_google_request_reaches_the_note_as_one_short_line():
    provider = Flaky(google_error("ClientError", 400, "INVALID_ARGUMENT", "Minimum allowed deadline is 10s. " * 40))
    r, _ = router(provider)
    with pytest.raises(LLMUnavailable) as raised:
        r.structured("intake", "s", "p", Answer)
    assert str(raised.value) == "intake: ClientError: 400 INVALID_ARGUMENT: Minimum allowed deadline is 10s"
    assert raised.value.__cause__ is not None  # the whole error stays on the cause, for the trace


def test_a_long_error_without_a_message_is_cut_to_one_line():
    provider = Flaky(ValueError("x\n" * 500))
    r, _ = router(provider)
    with pytest.raises(LLMUnavailable) as raised:
        r.structured("intake", "s", "p", Answer)
    assert "\n" not in str(raised.value) and len(str(raised.value)) <= len("intake: ") + 200


def test_the_case_lead_is_not_asked_again_after_a_timeout():
    provider = Flaky(ProviderTimeout("ServerError: 504 DEADLINE_EXCEEDED"))
    r, waits = router(provider)
    with pytest.raises(LLMUnavailable, match="no answer within 45 s"):
        r.structured("case_lead", "s", "p", Answer)
    assert (provider.requests, waits, r.retries) == (1, [], 0)


def test_when_the_case_leads_model_is_busy_its_fallback_is_asked_at_once():
    provider = Flaky(busy())
    r, waits = router(provider)
    assert r.structured("case_lead", "s", "p", Answer).ok
    assert provider.models == [LEAD, FALLBACK]
    assert (waits, r.fallbacks) == ([], 1)


def test_a_busy_fallback_sends_the_case_lead_down_the_chain_and_then_it_gives_up():
    provider = Flaky(busy(), busy(), busy(), busy())
    r, waits = router(provider)
    with pytest.raises(LLMUnavailable, match="busy after 4 tries"):
        r.structured("case_lead", "s", "p", Answer)
    assert provider.models == [LEAD, FALLBACK] + LITE
    assert waits == []


def test_no_fallback_after_a_timeout_or_an_error_that_is_ours():
    timed_out = Flaky(ProviderTimeout("ServerError: 504 DEADLINE_EXCEEDED"))
    r, _ = router(timed_out)
    with pytest.raises(LLMUnavailable):
        r.structured("case_lead", "s", "p", Answer)
    refused = Flaky(ValueError("400 INVALID_ARGUMENT"))
    r2, _ = router(refused)
    with pytest.raises(LLMUnavailable, match="INVALID_ARGUMENT"):
        r2.structured("case_lead", "s", "p", Answer)
    assert timed_out.models == refused.models == [LEAD]
    assert r.fallbacks == r2.fallbacks == 0


def test_the_repair_try_stays_on_the_fallback():
    provider = Flaky(busy())
    texts = ["not json", '{"ok": true}']
    original = provider.generate

    def generate(model, system, prompt, temperature, schema, timeout_s=None):
        if provider.errors:
            return original(model, system, prompt, temperature, schema, timeout_s)
        provider.models.append(model)
        return Completion(texts.pop(0))

    provider.generate = generate
    r, _ = router(provider)
    assert r.structured("case_lead", "s", "p", Answer).ok
    assert provider.models == [LEAD, FALLBACK, FALLBACK]


def test_these_jobs_have_a_fallback():
    jobs = settings.load_models().jobs
    minimax = "minimaxai/minimax-m3.1-flash"
    assert {name: job.fallback for name, job in jobs.items()} == {"intake": None, "injection_check": None,
                                                                  "communicator": None,
                                                                  "quarantined_reader": None,
                                                                  "case_lead": minimax,
                                                                  "reconciler": None,
                                                                  "reconciler_complex": minimax,
                                                                  "resolution_planner": None,
                                                                  "resolution_planner_complex": minimax,
                                                                  "independent_reviewer": "gemma-4-31b-it",
                                                                  "media_analyst": None, "ticket_summary": None,
                                                                  "risk_explanation": None,
                                                                  "simulated_customer": CUSTOMER_BACKUP,
                                                                  "baseline_agent": None, "tone_judge": None}


@pytest.mark.parametrize("job", ["intake", "communicator"])
def test_a_timeout_with_time_left_goes_to_the_next_model_at_once(job):
    provider = Flaky(ProviderTimeout("ReadTimeout: slow"))
    r, waits = router(provider)
    if job == "intake":
        assert r.structured(job, "s", "p", Answer).ok
    else:
        assert "".join(r.stream(job, "s", "p")) == "Hello. Bye."
    assert (provider.models, waits) == (LITE, [])
    assert r.answered_by() == ("google", LITE[1], "slow")


def test_each_job_has_its_own_time_limit():
    jobs = settings.load_models().jobs
    assert {name: job.timeout_s for name, job in jobs.items()} == {"intake": 20, "injection_check": 20,
                                                                   "communicator": 20,
                                                                   "quarantined_reader": 6, "case_lead": 45,
                                                                   "reconciler": 20, "reconciler_complex": 40,
                                                                   "resolution_planner": 20,
                                                                   "resolution_planner_complex": 20,
                                                                   "independent_reviewer": 20, "media_analyst": 7,
                                                                   "ticket_summary": 20, "risk_explanation": 20,
                                                                   "simulated_customer": 20, "baseline_agent": 20,
                                                                   "tone_judge": 20}


def test_the_router_gives_the_provider_the_jobs_time_limit():
    provider = Flaky(busy())
    r, _ = timed_router(provider, seconds_per_request=0)
    r.structured("case_lead", "s", "p", Answer)
    r.structured("intake", "s", "p", Answer)
    assert provider.timeouts == [45, 45, 20]  # the case lead's fallback is asked at once, with no wait


# the case lead's shared limit: all its tries together, waits included, within 45 s


class Clock:
    """a fake clock: each request takes `per_request` seconds, and each wait its own length."""

    def __init__(self, per_request: float):
        self.now, self.per_request = 0.0, per_request

    def __call__(self) -> float:
        return self.now


class Timed(Flaky):
    def __init__(self, clock: Clock, *errors, answers=None):
        super().__init__(*errors)
        self.clock = clock
        self.answers = list(answers or [])

    def generate(self, model, system, prompt, temperature, schema, timeout_s=None):
        if self.clock.per_request >= timeout_s:  # the answer would come after the limit: google says 504
            self.clock.now += timeout_s
            self.requests += 1
            self.timeouts.append(timeout_s)
            self.models.append(model)
            raise ProviderTimeout("ServerError: 504 DEADLINE_EXCEEDED")
        self.clock.now += self.clock.per_request
        if self.answers and not self.errors:
            self.requests += 1
            self.timeouts.append(timeout_s)
            self.models.append(model)
            return Completion(self.answers.pop(0))
        return super().generate(model, system, prompt, temperature, schema, timeout_s)


def timed_router(provider, seconds_per_request=10.0):
    clock = provider.clock if isinstance(provider, Timed) else Clock(seconds_per_request)
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        clock.now += seconds

    r = ModelRouter(settings.load_models(), tracing.Tracer(tracing.make_provider(None)),
                    {"google": lambda: provider, "groq": lambda: provider, "nvidia": lambda: provider},
                    sleep=sleep, clock=clock)
    return r, waits


def test_only_the_case_lead_has_45_seconds_for_all_its_tries():
    jobs = settings.load_models().jobs
    # the quarantined reader has 6 s in all and the media analyst 7 s, inside their check's 8 s; the reconciler
    # 20 s, then the code's sheet (on several issues 40 s: its fallback's sheets take longer); the ticket's summary
    # and risk explanation 15 s, then code's; the injection check 10 s beside intake, then the patterns
    assert {name: job.total_s for name, job in jobs.items()} == {"intake": 30, "injection_check": 10,
                                                                 "communicator": 20,
                                                                 "quarantined_reader": 6, "case_lead": 45,
                                                                 "reconciler": 20, "reconciler_complex": 40,
                                                                 "resolution_planner": 20,
                                                                 "resolution_planner_complex": 20,
                                                                 "independent_reviewer": 20, "media_analyst": 7,
                                                                 "ticket_summary": 15, "risk_explanation": 15,
                                                                 "simulated_customer": None, "baseline_agent": None,
                                                                 "tone_judge": None}


def test_each_retry_of_the_case_lead_gets_only_the_time_left():
    clock = Clock(per_request=10)
    provider = Timed(clock, busy(), busy())
    r, waits = timed_router(provider)
    assert r.structured("case_lead", "s", "p", Answer).ok
    # 45; the fallback at once with 35 left; the chain's first model at once with 25 left
    assert provider.timeouts == [45, 35, 25]
    assert provider.models == [LEAD, FALLBACK, LITE[0]]
    assert waits == [] and clock.now == 30


def test_busy_answers_never_take_the_case_lead_past_45_seconds():
    clock = Clock(per_request=20)  # google takes 20 s to say it is busy, as on 2026-11-12 (82 s in all)
    provider = Timed(clock, busy(), busy(), busy())
    r, waits = timed_router(provider)
    with pytest.raises(LLMUnavailable, match="no answer within 45 s"):
        r.structured("case_lead", "s", "p", Answer)
    # the fallback at once, then the chain's next model with the 5 s left, which time out; never a wait
    assert provider.requests == 3 and provider.timeouts == [45, 25, 5] and waits == []
    assert clock.now <= 45


def test_a_try_is_not_started_with_under_five_seconds_left():
    clock = Clock(per_request=41)
    provider = Timed(clock, busy())
    r, waits = timed_router(provider)
    with pytest.raises(LLMUnavailable, match="in all"):
        r.structured("case_lead", "s", "p", Answer)  # 41 s, then 4 s left: the fallback is not asked
    assert provider.requests == 1 and clock.now == 41 and waits == []


def test_the_repair_try_shares_the_45_seconds():
    clock = Clock(per_request=30)
    provider = Timed(clock, answers=["not json"])
    r, _ = timed_router(provider)
    with pytest.raises(LLMUnavailable, match="no answer within 45 s"):
        r.structured("case_lead", "s", "p", Answer)
    assert provider.timeouts == [45, 15]  # the repair try got only the 15 s left, and timed out
    assert clock.now == 45


def test_jobs_with_no_shared_limit_keep_their_limit_on_every_try():
    clock = Clock(per_request=19)
    provider = Timed(clock, busy(), busy())
    r, _ = timed_router(provider)
    assert r.structured("simulated_customer", "s", "p", Answer).ok
    assert provider.timeouts == [20, 20, 20]


def test_a_slow_intake_gets_the_next_model_with_the_time_left_and_never_past_30_seconds():
    clock = Clock(per_request=25)  # no answer comes within any limit
    provider = Timed(clock)
    r, waits = timed_router(provider)
    with pytest.raises(LLMUnavailable, match="no answer within 30 s in all"):
        r.structured("intake", "s", "p", Answer)
    assert (provider.models, provider.timeouts, waits, clock.now) == (LITE, [20, 10], [], 30)


def test_a_second_write_of_the_reply_shares_its_20_seconds():
    clock = Clock(per_request=1)
    provider = Timed(clock)
    r, _ = timed_router(provider)
    deadline = r.deadline("communicator")
    clock.now += 16  # the first write took 16 s and was thrown away
    with pytest.raises(LLMUnavailable, match="no answer within 20 s in all"):
        "".join(r.stream("communicator", "s", "p", deadline=deadline))
    assert provider.requests == 0  # no try is started with 4 s left


def test_google_gets_the_time_limit_with_each_request():
    client = GoogleClient("offline-test-key")
    assert client._config("s", 0.0, None, 45).http_options.timeout == 45000
    assert client._config("s", 0.0, Answer, 20).http_options.timeout == 20000


def test_google_never_gets_a_deadline_under_its_minimum():
    """google refuses one under 10 s (400 invalid argument, seen 2026-11-13 on the note reader's 6 s)."""
    client = GoogleClient("offline-test-key")
    assert client._config("s", 0.0, None, 6).http_options.timeout == 10000


def test_a_limit_under_googles_minimum_is_kept_on_our_side(monkeypatch):
    import threading

    client = GoogleClient("offline-test-key")
    release = threading.Event()

    def slow(**kwargs):
        release.wait(5)
        return None

    monkeypatch.setattr(client._client.models, "generate_content", slow)
    with pytest.raises(ProviderTimeout, match="0.2 s"):
        client.generate("m", "s", "p", 0.0, None, 0.2)
    release.set()


def test_a_slow_answer_is_cut_at_the_limit_in_all():
    """an http client's own limit counts each wait apart, so an answer that comes slowly is never cut by it; ours
    counts the whole request."""
    import time

    import httpx

    from hivemind_agents.llm import GroqClient

    def slow(request):
        time.sleep(1.5)
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    client = GroqClient("offline-test-key", httpx.Client(transport=httpx.MockTransport(slow)))
    started = time.monotonic()
    with pytest.raises(ProviderTimeout, match="0.2 s"):
        client.generate("m", "s", "p", 0.0, None, 0.2)
    assert time.monotonic() - started < 1.0


def test_google_gets_the_answer_shape_without_its_limits():
    """google refused the reconciler's full shape with its length limits (400 invalid argument, 2026-11-13); the
    router checks every answer against the full shape itself."""
    from hivemind_agents.capabilities.reconciler import ReconcilerAnswer
    from hivemind_agents.llm import LIMIT_DROPS

    sent = GoogleClient("offline-test-key")._config("s", 0.0, ReconcilerAnswer, 20).response_json_schema

    def keywords(node):
        if isinstance(node, dict):
            for key, value in node.items():
                yield key
                yield from keywords(value)
        elif isinstance(node, list):
            for value in node:
                yield from keywords(value)

    assert not LIMIT_DROPS & set(keywords(sent))
    assert "facts" in sent["properties"] and "$defs" in sent


# a model's daily quota used up: the next model of the job's chain, at once, and skipped by later calls

LITE = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
BIG = "openai/gpt-oss-120b"


def used_up(retry_s=None):
    return QuotaUsedUp("ClientError: 429 RESOURCE_EXHAUSTED: You exceeded your current quota [per day]", retry_s)


class Now:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def chain_router(provider, now=None):
    waits = []
    r = ModelRouter(settings.load_models(), tracing.Tracer(tracing.make_provider(None)),
                    {"google": lambda: provider, "groq": lambda: provider, "nvidia": lambda: provider},
                    sleep=waits.append, clock=now or Now())
    return r, waits


def test_each_job_asks_its_models_in_this_order():
    jobs = settings.load_models().jobs
    assert {name: [m for _, m in job.models_in_turn()] for name, job in jobs.items()} == {
        "intake": LITE, "injection_check": LITE, "communicator": LITE, "quarantined_reader": LITE, "reconciler": LITE,
        "resolution_planner": LITE, "ticket_summary": LITE, "risk_explanation": LITE,
        "case_lead": [BIG, FALLBACK] + LITE, "reconciler_complex": [BIG, FALLBACK] + LITE,
        "resolution_planner_complex": [BIG, FALLBACK] + LITE,
        "independent_reviewer": [BIG, "gemma-4-31b-it"], "media_analyst": ["gemini-3.6-flash"],
        "simulated_customer": [CUSTOMER, CUSTOMER_BACKUP], "baseline_agent": [BIG],
        "tone_judge": [CUSTOMER]}


def test_a_used_up_model_sends_the_call_to_the_next_one_at_once():
    provider = Flaky(used_up())
    r, waits = chain_router(provider)
    assert r.structured("intake", "s", "p", Answer).ok
    assert (provider.models, waits, r.fallbacks, r.calls) == (LITE[:2], [], 1, 1)
    assert r.answered_by() == ("google", LITE[1], "used up for today")


def test_the_simulated_customer_goes_on_with_its_backup_once_its_model_is_used_up():
    provider = Flaky(used_up())
    r, waits = chain_router(provider)
    assert r.structured("simulated_customer", "s", "p", Answer).ok
    assert (provider.models, waits) == ([CUSTOMER, CUSTOMER_BACKUP], [])
    assert r.answered_by() == ("groq", CUSTOMER_BACKUP, "used up for today")


def test_later_calls_of_every_job_skip_a_used_up_model_without_asking_it():
    provider = Flaky(used_up())
    r, _ = chain_router(provider)
    r.structured("intake", "s", "p", Answer)
    provider.models.clear()
    r.structured("reconciler", "s", "p", Answer)
    assert "".join(r.stream("communicator", "s", "p")) == "Hello. Bye."
    assert provider.models == [LITE[1], LITE[1]]


def test_a_used_up_model_is_asked_again_once_its_time_has_passed():
    now = Now()
    provider = Flaky(used_up(retry_s=600))
    r, _ = chain_router(provider, now)
    r.structured("intake", "s", "p", Answer)
    now.t += 599
    r.structured("intake", "s", "p", Answer)
    now.t += 2
    r.structured("intake", "s", "p", Answer)
    assert provider.models == [LITE[0], LITE[1], LITE[1], LITE[0]]


@pytest.mark.parametrize("retry_s, rest", [(None, DAY_REST_S), (5, MIN_REST_S), (37851, 37851)])
def test_how_long_a_used_up_model_is_skipped(retry_s, rest):
    now = Now()
    provider = Flaky(used_up(retry_s))
    r, _ = chain_router(provider, now)
    r.structured("intake", "s", "p", Answer)
    now.t += rest - 1
    r.structured("intake", "s", "p", Answer)
    now.t += 1
    r.structured("intake", "s", "p", Answer)
    assert provider.models == [LITE[0], LITE[1], LITE[1], LITE[0]]


def test_when_every_model_is_used_up_there_is_no_answer_and_no_wait():
    provider = Flaky(*[used_up() for _ in LITE])
    r, waits = chain_router(provider)
    with pytest.raises(AllUsedUp, match="every model's daily quota is used up"):
        r.structured("intake", "s", "p", Answer)
    assert (provider.models, waits) == (LITE, [])
    with pytest.raises(LLMUnavailable, match="every model's daily quota is used up"):  # nothing is sent
        r.structured("ticket_summary", "s", "p", Answer)
    assert (provider.requests, r.calls) == (len(LITE), 1)


def test_the_next_model_gets_its_own_tries_when_busy():
    provider = Flaky(used_up(), busy(), busy())
    r, waits = chain_router(provider)
    assert r.structured("intake", "s", "p", Answer).ok
    assert (provider.models, waits) == ([LITE[0]] + [LITE[1]] * 3, list(BUSY_WAITS))


def test_the_case_lead_goes_down_the_chain_when_its_fallback_is_used_up_too():
    provider = Flaky(used_up(), used_up())
    r, waits = chain_router(provider)
    assert r.structured("case_lead", "s", "p", Answer).ok
    assert (provider.models, waits) == ([BIG, FALLBACK, LITE[0]], [])
    assert r.answered_by() == ("google", LITE[0], "used up for today")


def test_a_busy_case_lead_skips_a_used_up_fallback():
    provider = Flaky(busy(), used_up())
    r, _ = chain_router(provider)
    r.structured("case_lead", "s", "p", Answer)  # busy, and its fallback is used up for today
    provider.models.clear()
    provider.errors.append(busy())
    assert r.structured("case_lead", "s", "p", Answer).ok
    assert provider.models == [BIG, LITE[0]]
    assert r.answered_by() == ("google", LITE[0], "busy")


def test_the_reviewer_and_the_photo_reader_have_no_chain():
    reviewer = Flaky(used_up(), used_up())
    r, waits = chain_router(reviewer)
    with pytest.raises(AllUsedUp):
        r.structured("independent_reviewer", "s", "p", Answer)
    photos = Flaky(used_up())
    r2, waits2 = chain_router(photos)
    with pytest.raises(AllUsedUp):
        r2.structured("media_analyst", "s", "p", Answer)
    assert (reviewer.models, photos.models, waits, waits2) == ([BIG, "gemma-4-31b-it"], ["gemini-3.6-flash"], [], [])


def test_a_stream_goes_to_the_next_model_when_used_up_before_its_first_piece():
    provider = Flaky(used_up())
    r, waits = chain_router(provider)
    assert "".join(r.stream("communicator", "s", "p")) == "Hello. Bye."
    assert (provider.models, waits) == (LITE[:2], [])
    assert r.answered_by() == ("google", LITE[1], "used up for today")


def google_429(*details):
    from google.genai import errors

    return errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "details": list(details),
                                              "message": "You exceeded your current quota, please check your plan "
                                                         "and billing details. For more information on this error"}})


def quota(quota_id):
    return {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
            "violations": [{"quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
                            "quotaId": quota_id, "quotaValue": "20"}]}


RETRY = {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "37851s"}


def test_a_google_429_says_which_limit_it_is():
    day = GoogleClient._busy(google_429(quota("GenerateRequestsPerDayPerProjectPerModel-FreeTier"), RETRY))
    minute = GoogleClient._busy(google_429(quota("GenerateRequestsPerMinutePerProjectPerModel-FreeTier"),
                                           {**RETRY, "retryDelay": "20s"}))
    both = GoogleClient._busy(google_429(quota("GenerateRequestsPerMinutePerProjectPerModel-FreeTier"),
                                         quota("GenerateRequestsPerDayPerProjectPerModel-FreeTier")))
    bare = GoogleClient._busy(google_429())
    assert isinstance(day, QuotaUsedUp) and day.retry_s == 37851.0 and str(day).endswith("[per day]")
    assert type(minute) is MinuteFull and minute.retry_s == 20.0 and str(minute).endswith("[per minute]")
    assert isinstance(both, QuotaUsedUp)
    assert type(bare) is ProviderBusy and "[per" not in str(bare)


def test_a_chain_models_toml_cannot_resolve_is_refused():
    head = '[providers.google]\nkey_env = "K"\n'
    with pytest.raises(ValueError, match="nowhere:m"):
        settings.load_models(head + '[chains]\nlite = ["nowhere:m"]\n')
    with pytest.raises(ValueError, match="'gone'"):
        settings.load_models(head + '[jobs.x]\nprovider = "google"\nmodel = "m"\nchain = "gone"\n')



# a model that fails 5 tries in a row, in any job, rests: every call passes it over for a minute (the circuit breaker)


class AlwaysBusy(Flaky):
    def generate(self, model, system, prompt, temperature, schema, timeout_s=None):
        self.models.append(model)
        raise busy()


def busy_calls(r, provider, n):
    """n intake calls whose first model is busy and whose next one answers."""
    for _ in range(n):
        provider.errors.append(busy())
        assert r.structured("intake", "s", "p", Answer).ok


def test_a_model_that_fails_five_tries_in_a_row_rests_for_a_minute():
    now = Now()
    provider = Flaky()
    r, waits = chain_router(provider, now)
    busy_calls(r, provider, FAILS_TO_REST)
    provider.models.clear()
    assert r.structured("intake", "s", "p", Answer).ok
    assert "".join(r.stream("communicator", "s", "p")) == "Hello. Bye."
    assert provider.models == [LITE[1], LITE[1]]  # not asked at all
    assert r.answered_by() == ("google", LITE[1], RESTING)
    now.t += REST_S
    provider.models.clear()
    r.structured("intake", "s", "p", Answer)
    assert provider.models == [LITE[0]] and waits == []


def test_an_answer_ends_the_run_of_failed_tries():
    provider = Flaky()
    r, _ = chain_router(provider)
    busy_calls(r, provider, FAILS_TO_REST - 1)
    r.structured("intake", "s", "p", Answer)  # the first model answers
    busy_calls(r, provider, FAILS_TO_REST - 1)
    provider.models.clear()
    r.structured("intake", "s", "p", Answer)
    assert provider.models == [LITE[0]]


def test_a_rested_model_that_fails_again_rests_again_at_once():
    now = Now()
    provider = Flaky()
    r, _ = chain_router(provider, now)
    busy_calls(r, provider, FAILS_TO_REST)
    now.t += REST_S
    busy_calls(r, provider, 1)
    provider.models.clear()
    r.structured("intake", "s", "p", Answer)
    assert provider.models == [LITE[1]]


def test_timeouts_count_and_the_rest_reaches_every_job():
    provider = Flaky(*[ProviderTimeout("no answer within 6 s") for _ in range(FAILS_TO_REST)])
    r, _ = chain_router(provider)
    for _ in range(FAILS_TO_REST):  # the note reader: one try, no retry after a timeout
        with pytest.raises(LLMUnavailable):
            r.structured("quarantined_reader", "s", "p", Answer)
    provider.models.clear()
    r.structured("intake", "s", "p", Answer)
    r.structured("case_lead", "s", "p", Answer)
    provider.errors += [busy(), busy()]
    r.structured("case_lead", "s", "p", Answer)  # busy, its fallback busy: past the resting 3.5, down the chain
    assert provider.models == [LITE[1], BIG, BIG, FALLBACK, LITE[1]]


def test_a_model_that_starts_to_rest_during_a_call_is_not_waited_for():
    provider = AlwaysBusy()
    r, waits = chain_router(provider)
    for _ in range(2):  # each call: the first model once, the second twice
        with pytest.raises(LLMUnavailable, match="busy after 3 tries"):
            r.structured("intake", "s", "p", Answer)
    provider.models.clear()
    waits.clear()
    with pytest.raises(LLMUnavailable, match="is resting after 5 failed tries in a row"):
        r.structured("intake", "s", "p", Answer)
    assert (provider.models, waits) == (LITE, [])


def test_when_every_model_rests_there_is_no_answer_at_once_and_it_is_not_all_used_up():
    provider = AlwaysBusy()
    r, _ = chain_router(provider)
    for _ in range(4):  # 5 failed tries in a row on each model
        with pytest.raises(LLMUnavailable):
            r.structured("intake", "s", "p", Answer)
    provider.models.clear()
    with pytest.raises(LLMUnavailable, match="no model to ask now") as caught:
        r.structured("intake", "s", "p", Answer)
    assert not isinstance(caught.value, AllUsedUp)  # a busy spell is not a used-up day: no unread ticket
    assert provider.models == []


def test_a_busy_model_and_a_used_up_one_are_not_all_used_up():
    provider = Flaky(busy(), used_up())
    r, waits = chain_router(provider)
    with pytest.raises(LLMUnavailable, match="no model to ask now") as caught:
        r.structured("intake", "s", "p", Answer)
    assert not isinstance(caught.value, AllUsedUp)
    assert (provider.models, waits) == (LITE, [])


# a model whose per-minute limit is reached (our own use, not its health) is passed over until the time the provider
# states, by every call; it never rests for it


def full(retry_s=20.0):
    return MinuteFull("ClientError: 429 RESOURCE_EXHAUSTED [per minute]", retry_s)


def test_a_full_model_is_passed_over_by_every_call_until_its_stated_time():
    now = Now()
    provider = Flaky(full(20))
    r, waits = chain_router(provider, now)
    assert r.structured("intake", "s", "p", Answer).ok
    assert r.answered_by() == ("google", LITE[1], FULL)
    now.t += 19
    r.structured("reconciler", "s", "p", Answer)
    assert "".join(r.stream("communicator", "s", "p")) == "Hello. Bye."
    now.t += 1
    r.structured("intake", "s", "p", Answer)
    assert (provider.models, waits) == ([LITE[0], LITE[1], LITE[1], LITE[1], LITE[0]], [])


def test_the_next_message_skips_a_full_model_too():
    import copy

    provider = Flaky(full(20))
    r, _ = chain_router(provider)
    r.structured("intake", "s", "p", Answer)
    provider.models.clear()
    copy.copy(r).structured("intake", "s", "p", Answer)  # each message gets its own copy of the router
    assert provider.models == [LITE[1]]


def test_a_stated_time_over_a_minute_is_kept_to_a_minute():
    now = Now()
    provider = Flaky(full(3600))
    r, _ = chain_router(provider, now)
    r.structured("intake", "s", "p", Answer)
    now.t += FULL_MAX_S
    provider.models.clear()
    r.structured("intake", "s", "p", Answer)
    assert provider.models == [LITE[0]]


def test_a_full_model_never_rests_for_it():
    now = Now()
    provider = Flaky()
    r, _ = chain_router(provider, now)
    for _ in range(FAILS_TO_REST + 1):
        provider.errors.append(full(20))
        r.structured("intake", "s", "p", Answer)
        now.t += 20
    provider.models.clear()
    r.structured("intake", "s", "p", Answer)
    assert provider.models == [LITE[0]]


def test_a_full_case_lead_goes_down_the_chain_at_once_and_its_note_says_why():
    provider = Flaky(full(7))  # groq: 8,000 tokens a minute
    r, waits = chain_router(provider)
    assert r.structured("case_lead", "s", "p", Answer).ok
    assert (provider.models, waits) == ([BIG, FALLBACK], [])
    assert r.answered_by() == ("nvidia", FALLBACK, FULL)


def test_when_every_model_is_full_the_call_waits_for_the_first_to_have_room():
    provider = Timed(Clock(1.0), full(20), full(8))
    r, waits = timed_router(provider)
    assert r.structured("intake", "s", "p", Answer).ok
    assert (provider.models, waits) == ([LITE[0], LITE[1], LITE[1]], [8.0])  # 3.1 has room first, 8 s after it said
    assert r.answered_by() == ("google", LITE[1], FULL)


def test_the_jobs_own_model_answers_when_it_has_room_first():
    provider = Timed(Clock(1.0), full(5), full(20))
    r, waits = timed_router(provider)
    assert r.structured("intake", "s", "p", Answer).ok
    assert (provider.models, waits) == ([LITE[0], LITE[1], LITE[0]], [4.0])
    assert r.answered_by() == ("google", LITE[0], "")


def test_no_wait_for_room_past_the_jobs_time():
    provider = Timed(Clock(1.0), full(40), full(40))
    r, waits = timed_router(provider)
    with pytest.raises(LLMUnavailable, match="has room again in 39 s, past the job's 30 s"):
        r.structured("intake", "s", "p", Answer)
    assert (provider.models, waits) == (LITE, [])


def test_a_call_that_starts_when_every_model_is_full_waits_for_room():
    provider = Timed(Clock(1.0), full(20), full(25))
    r, waits = timed_router(provider)
    with pytest.raises(LLMUnavailable, match="past the job's 15 s"):  # 3.5 has room only at 21 s
        r.structured("ticket_summary", "s", "p", Answer)
    provider.models.clear()
    assert r.structured("intake", "s", "p", Answer).ok  # starts at 2 s: 3.5 has room at 21 s, within its 30 s
    assert (provider.models, waits) == ([LITE[0]], [19.0])


def test_a_full_model_that_states_no_time_is_asked_again_after_a_wait_and_never_rests():
    provider = Flaky(full(None), full(None))
    r, waits = chain_router(provider)
    assert r.structured("intake", "s", "p", Answer).ok
    assert (provider.models, waits) == ([LITE[0], LITE[1], LITE[1]], [BUSY_WAITS[1]])
    for _ in range(FAILS_TO_REST):
        provider.errors.append(full(None))
        r.structured("intake", "s", "p", Answer)
    provider.models.clear()
    r.structured("intake", "s", "p", Answer)
    assert provider.models == [LITE[0]]


def test_still_full_after_three_tries_means_no_answer():
    provider = Timed(Clock(1.0), full(5), full(6), full(5))
    r, waits = timed_router(provider)
    with pytest.raises(LLMUnavailable, match="full for this minute after 3 tries"):
        r.structured("intake", "s", "p", Answer)
    assert (provider.models, waits) == ([LITE[0], LITE[1], LITE[0]], [4.0])
