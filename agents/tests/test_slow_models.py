"""a model slow to answer: the job's next model is asked beside it, and the first good answer counts. fake providers
whose answers wait on events, so no test depends on how fast this computer is; no network."""

import queue
import threading
from dataclasses import replace

import pytest
from pydantic import BaseModel

from hivemind_agents import settings, tracing
from hivemind_agents.llm import (FAILS_TO_REST, Completion, LLMUnavailable, MinuteFull, ModelRouter, ProviderBusy,
                                 ProviderTimeout, QuotaUsedUp, _Came, _pieces_of, _Reader)

FIRST, SECOND = "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"
SOON = 0.05  # how long the tests' jobs wait before the next model is asked


class Answer(BaseModel):
    ok: bool


class Models:
    """each model's behaviour by name: an event to wait for first (none: at once), then its answer or its error."""

    def __init__(self, **behaviour):
        self.behaviour = {FIRST: behaviour.get("first", (None, '{"ok": true}')),
                          SECOND: behaviour.get("second", (None, '{"ok": true}'))}
        self.asked, self.ended, self.limits = [], [], {}
        self.pieces_read = {FIRST: 0, SECOND: 0}
        self.all_ended = threading.Condition()

    def _give(self, model):
        self.asked.append(model)
        wait_for, gives = self.behaviour[model]
        if wait_for is not None:
            assert wait_for.wait(10), "the test never let this model answer"
        return gives

    def _end(self, model):
        with self.all_ended:
            self.ended.append(model)
            self.all_ended.notify_all()

    def wait_ended(self, count):
        with self.all_ended:
            assert self.all_ended.wait_for(lambda: len(self.ended) >= count, timeout=10)

    def generate(self, model, system, prompt, temperature, schema, timeout_s=None, images=None):
        self.limits[model] = timeout_s
        gives = self._give(model)
        try:
            if isinstance(gives, Exception):
                raise gives
            return Completion(gives, 100, 10)
        finally:
            self._end(model)

    def stream(self, model, system, prompt, temperature, on_done, timeout_s=None):
        self.limits[model] = timeout_s
        gives = self._give(model)
        try:
            for piece in gives if isinstance(gives, list) else [gives]:
                if isinstance(piece, Exception):
                    raise piece
                self.pieces_read[model] += 1
                yield piece
            on_done(Completion("".join(gives), 100, 10))
        finally:
            self._end(model)


def router(provider, **changes):
    models = settings.load_models()
    jobs = {name: replace(job, next_after_s=SOON, **changes) if job.next_after_s else job
            for name, job in models.jobs.items()}
    return ModelRouter(replace(models, jobs=jobs), tracing.Tracer(tracing.make_provider(None)),
                       {"google": lambda: provider}, sleep=lambda s: None)


def test_the_jobs_a_customer_waits_on_have_a_second_model_ready():
    jobs = settings.load_models().jobs
    assert {name for name, job in jobs.items() if job.next_after_s is not None} == {
        "intake", "injection_check", "communicator", "quarantined_reader"}
    for job in jobs.values():
        if job.next_after_s is not None:  # there is one to ask, and time for its answer
            assert len(job.models_in_turn()) >= 2 and job.next_after_s < min(job.timeout_s, job.total_s) / 2


def test_a_model_that_answers_in_time_is_asked_alone():
    provider = Models()
    r = router(provider)
    assert r.structured("intake", "s", "p", Answer).ok
    assert provider.asked == [FIRST] and r.answered_by() == ("google", FIRST, "")
    assert "".join(r.stream("communicator", "s", "p")) and provider.asked == [FIRST, FIRST]


def test_a_slow_model_gets_the_next_one_beside_it_and_the_first_answer_counts():
    never = threading.Event()
    provider = Models(first=(never, '{"ok": false}'))
    r = router(provider)
    assert r.structured("intake", "s", "p", Answer).ok is True
    assert provider.asked == [FIRST, SECOND] and r.answered_by() == ("google", SECOND, "slow")
    assert (r.calls, r.fallbacks, r.tokens) == (1, 1, 110)
    never.set()


def test_the_slow_model_may_still_be_first():
    late, never = threading.Event(), threading.Event()

    class Late(Models):
        def generate(self, model, *rest, **more):
            if model == SECOND:
                late.set()  # the first answers just after the second was asked
            return super().generate(model, *rest, **more)

    provider = Late(first=(late, '{"ok": true}'), second=(never, '{"ok": false}'))
    r = router(provider)
    assert r.structured("intake", "s", "p", Answer).ok is True
    assert provider.asked == [FIRST, SECOND] and r.answered_by() == ("google", FIRST, "")
    assert r.fallbacks == 0
    never.set()


@pytest.mark.parametrize("error", [ProviderBusy("503"), QuotaUsedUp("429 per day", 3600.0), MinuteFull("429", 30.0),
                                   ValueError("400")])
def test_an_error_of_the_second_model_does_not_end_the_wait_for_the_first(error):
    second_failed = threading.Event()

    class Second(Models):
        def _end(self, model):
            super()._end(model)
            if model == SECOND:
                second_failed.set()

    provider = Second(first=(second_failed, '{"ok": true}'), second=(None, error))
    r = router(provider)
    assert r.structured("intake", "s", "p", Answer).ok
    assert r.answered_by() == ("google", FIRST, "")
    out = [m["model"] for m in r.out_now()]  # what the next calls know of it
    assert out == ([SECOND] if isinstance(error, (QuotaUsedUp, MinuteFull)) else [])


def test_when_both_fail_the_call_goes_on_as_after_any_failure():
    second_failed = threading.Event()

    class Both(Models):
        def _end(self, model):
            super()._end(model)
            if model == SECOND:
                second_failed.set()

    provider = Both(first=(second_failed, ProviderTimeout("slow")), second=(None, ProviderBusy("503")))
    r = router(provider)
    with pytest.raises(LLMUnavailable):
        r.structured("intake", "s", "p", Answer)
    assert provider.asked[:2] == [FIRST, SECOND] and len(provider.asked) <= 6


def test_with_no_other_model_free_the_slow_one_is_waited_for():
    late = threading.Event()
    provider = Models(first=(late, '{"ok": true}'), second=(None, QuotaUsedUp("429 per day", 3600.0)))
    r = router(provider)
    r._note(("google", SECOND), QuotaUsedUp("429 per day", 3600.0))
    threading.Timer(4 * SOON, late.set).start()
    assert r.structured("intake", "s", "p", Answer).ok
    assert provider.asked == [FIRST]


def test_a_model_that_hangs_call_after_call_comes_to_rest_though_the_second_always_answers():
    gate = threading.Event()
    provider = Models(first=(gate, ProviderTimeout("no answer within 10 s")))
    r = router(provider)
    for _ in range(FAILS_TO_REST):
        assert r.structured("intake", "s", "p", Answer).ok
    assert r.out_now() == []
    gate.set()  # the requests left behind end at their own limit
    provider.wait_ended(2 * FAILS_TO_REST)
    for _ in range(200):
        if r.out_now():
            break
        threading.Event().wait(0.01)
    assert [m["model"] for m in r.out_now()] == [FIRST]
    provider.asked.clear()
    assert r.structured("intake", "s", "p", Answer).ok and provider.asked == [SECOND]


def test_a_reply_is_written_whole_by_the_model_whose_words_come_first():
    never = threading.Event()
    provider = Models(first=(never, ["Mine. ", "All mine."]), second=(None, ["Hello. ", "Bye."]))
    r = router(provider)
    assert list(r.stream("communicator", "s", "p")) == ["Hello. ", "Bye."]
    assert provider.asked == [FIRST, SECOND] and r.answered_by() == ("google", SECOND, "slow")
    assert r.tokens == 110  # the answer that was used
    never.set()
    provider.wait_ended(2)
    assert provider.pieces_read[FIRST] <= 1  # the one left behind stops at its first piece


def test_a_piece_the_other_model_had_already_sent_never_gets_into_the_reply():
    came, whole = queue.Queue(), Completion("Hello. Bye.", 100, 10)
    for what in (_Came(0, "Mine. "), _Came(1, "Bye."), _Came(0, "All mine."), _Came(1, whole)):
        came.put(what)
    writer, finished = _Reader(1, queue.Queue(), lambda on_done: iter(())), []
    assert list(_pieces_of(writer, _Came(1, "Hello. "), came, finished.append)) == ["Hello. ", "Bye."]
    assert finished == [whole]


@pytest.mark.parametrize("way", ["answer", "stream"])
def test_the_second_model_gets_only_the_time_that_is_left(way):
    never = threading.Event()
    provider = Models(first=(never, '{"ok": true}'))
    r = router(provider, timeout_s=5.0, retry_timeouts=False)
    if way == "answer":
        r.structured("intake", "s", "p", Answer)
    else:
        list(r.stream("communicator", "s", "p"))
    never.set()
    assert provider.limits[SECOND] <= provider.limits[FIRST] - SOON + 0.001


def test_a_reply_that_breaks_off_after_its_first_words_is_not_finished_by_another_model():
    never = threading.Event()
    provider = Models(first=(never, ["x"]), second=(None, ["Hello. ", ProviderBusy("503")]))
    r = router(provider)
    got = []
    with pytest.raises(LLMUnavailable):
        for piece in r.stream("communicator", "s", "p"):
            got.append(piece)
    assert got == ["Hello. "] and provider.asked == [FIRST, SECOND]
    never.set()


def test_no_first_words_from_either_model_ends_within_the_time():
    never = threading.Event()
    provider = Models(first=(never, ["x"]), second=(never, ["y"]))
    r = router(provider, timeout_s=6 * SOON, retry_timeouts=False)
    with pytest.raises(LLMUnavailable, match="no answer within|no first words"):
        list(r.stream("communicator", "s", "p"))
    never.set()


def test_a_reader_who_stops_early_stops_the_writing():
    never = threading.Event()
    provider = Models(first=(never, ["x"]), second=(None, ["One. "] + ["More. "] * 500))
    r = router(provider)
    pieces = r.stream("communicator", "s", "p")
    assert next(pieces) == "One. "
    pieces.close()
    never.set()
    provider.wait_ended(2)
