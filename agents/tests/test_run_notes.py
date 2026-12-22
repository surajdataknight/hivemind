"""how each message ran, kept with its answer: the parts and every AI call, read from the run's own spans."""

import json
import logging

import pytest

from hivemind_agents import llm as llm_module, tracing
from hivemind_agents.llm import LLMUnavailable
from scripted import NO_EXTRA_CHECKS, draft, issue
from test_llm import BIG, FALLBACK, LITE, Answer, Flaky, busy, chain_router, used_up


def test_two_models_stopping_inside_one_call_are_both_noted_in_fixed_words():
    provider = Flaky(used_up(), busy())
    r, _ = chain_router(provider)
    tracer = r._tracer
    with tracer.run("conv", "cust", "hi") as run:
        with tracer.capability("case_lead", uses_llm=True):
            assert r.structured("case_lead", "s", "p", Answer).ok
        notes = tracer.notes.current()
    (call,) = notes["calls"]
    assert (call["job"], call["model"]) == ("case_lead", LITE[0])
    assert call["moves"] == [[BIG, "used up"], [FALLBACK, "busy"]]  # never the provider's own words
    assert [p[0] for p in notes["parts"]] == ["case_lead"] and notes["parts"][0][2] is not None
    assert tracer.notes.ran(run.get_span_context().trace_id) is None  # dropped when the run ends


def test_a_call_no_model_answered_is_kept_as_failed_and_a_part_still_going_has_no_seconds():
    provider = Flaky(ValueError("boom"))
    r, _ = chain_router(provider)
    tracer = r._tracer
    with tracer.run("conv", "cust", "hi"):
        with tracer.capability("intake", uses_llm=True):
            with pytest.raises(LLMUnavailable):
                r.structured("intake", "s", "p", Answer)
            notes = tracer.notes.current()
    (call,) = notes["calls"]
    assert call["model"] is None and call["job"] == "intake" and call["tokens"] == 0
    assert notes["parts"] == [["intake", notes["parts"][0][1], None]]


def test_outside_a_run_nothing_is_kept():
    tracer = tracing.Tracer(tracing.make_provider(None))
    with tracer.capability("intake"):
        assert tracer.notes.current() is None


def test_a_fault_in_the_notes_never_reaches_the_call(monkeypatch, caplog):
    provider = Flaky()
    r, _ = chain_router(provider)
    tracer = r._tracer

    def broken(span):
        raise RuntimeError("on purpose")

    monkeypatch.setattr(tracer.notes, "_finish", broken)
    with caplog.at_level(logging.ERROR, logger="hivemind_agents"):
        with tracer.run("conv", "cust", "hi"):
            assert r.structured("intake", "s", "p", Answer).ok
    assert "run notes could not keep the end" in caplog.text


def test_the_move_words_are_the_routers_fixed_ones():
    assert set(llm_module.SHORT.values()) == {"used up", "resting", "full"}


@pytest.mark.db
def test_an_answer_keeps_how_its_message_ran_and_the_customer_never_sees_it(chat_as, data, model):
    fault = data.fault("missing_item", "store_miss")
    model.intakes.append(draft(issues=[issue("item_missing_or_wrong", order_id=fault["order_id"], items=["butter"])],
                               sentiment="negative"))
    model.intakes.append(NO_EXTRA_CHECKS)
    chat = chat_as(fault["customer_id"])
    done = chat.say(f"Butter was missing from my order {fault['order_id']}.")
    meta = chat.stored()[-1]["meta"]
    ran = meta["ran"]
    assert len(ran["calls"]) == meta["llm_calls"] == done["llm_calls"]  # the ticket's calls too, when it has one
    assert sum(c["tokens"] for c in ran["calls"]) == meta["llm_tokens"]
    assert {c["job"] for c in ran["calls"]} >= {"intake", "injection_check"}
    assert all(c["model"] for c in ran["calls"])
    names = [p[0] for p in ran["parts"]]
    assert {"input_guard", "intake_triage", "case_manager"} <= set(names)
    assert all(p[2] is not None for p in ran["parts"])
    assert 0 < ran["s"] < 60 and all(0 <= p[1] <= ran["s"] for p in ran["parts"])
    assert '"ran"' not in json.dumps(chat.shown(), default=str) and "intake" not in json.dumps(chat.shown()[-1])
    assert len(json.dumps(ran)) < 4000
