"""groq, the case lead's fallback provider: the strict answer shape, the request, which answers count as busy or a
timeout, and the move from a busy gemini to groq. offline: a fake http transport, no request leaves the machine."""

import json

import httpx
import pytest

from hivemind_agents import settings, tracing
from hivemind_agents.contracts import PlanV1
from hivemind_agents.llm import (LIMIT_DROPS, Completion, GroqClient, LLMUnavailable, MinuteFull, ModelRouter,
                                 NvidiaClient, ProviderBusy, ProviderTimeout, QuotaUsedUp, provider_clients,
                                 strict_schema)
from test_answer_shapes import SHAPES

PLAN = {"tasks": [{"task_id": "t1", "capability": "bags", "params": {"order_id": None, "code": None},
                   "depends_on": [], "reason": "count the bags", "expects": "one bag short"}],
        "stop_condition": "two sources agree", "rationale_summary": "short"}


def objects(node):
    """every schema object (a node with properties) inside a schema."""
    if isinstance(node, dict):
        if "properties" in node:
            yield node
        for key, value in node.items():
            yield from objects(list(value.values()) if key in ("properties", "$defs") else value)
    elif isinstance(node, list):
        for item in node:
            yield from objects(item)


def keywords(node):
    """every schema keyword used, not counting property names."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from keywords(list(value.values()) if key in ("properties", "$defs") else value)
    elif isinstance(node, list):
        for item in node:
            yield from keywords(item)


@pytest.mark.parametrize("name", sorted(SHAPES))
def test_every_answer_shape_fits_groqs_strict_mode(name):
    schema = strict_schema(SHAPES[name])
    found = list(objects(schema))
    assert found
    for node in found:
        assert node["required"] == list(node["properties"])  # every property required
        assert node["additionalProperties"] is False
    assert not LIMIT_DROPS & set(keywords(schema))


def test_an_optional_value_stays_nullable_and_a_reference_stands_alone():
    schema = strict_schema(PlanV1)
    params = schema["$defs"]["TaskParams"]["properties"]
    assert {"type": "null"} in params["order_id"]["anyOf"]
    assert schema["$defs"]["TaskSpec"]["properties"]["params"] == {"$ref": "#/$defs/TaskParams"}


def test_a_field_named_like_a_keyword_is_kept():
    from pydantic import BaseModel

    class Odd(BaseModel):
        pattern: str
        title: str = ""

    assert list(strict_schema(Odd)["properties"]) == ["pattern", "title"]


# the request and the answers


def client(handler) -> GroqClient:
    return GroqClient("gsk_test", http=httpx.Client(transport=httpx.MockTransport(handler)))


def answering(content: str, seen: list):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}],
                                         "usage": {"prompt_tokens": 900, "completion_tokens": 120}})

    return handler


def test_the_request_asks_for_the_plan_in_strict_mode():
    seen = []
    done = client(answering(json.dumps(PLAN), seen)).generate("openai/gpt-oss-20b", "sys", "prompt", 0.0, PlanV1, 45)
    (request,) = seen
    body = json.loads(request.content)
    assert request.url == GroqClient.URL and request.headers["Authorization"] == "Bearer gsk_test"
    assert body["model"] == "openai/gpt-oss-20b" and body["temperature"] == 0.0
    assert body["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "prompt"}]
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["response_format"]["json_schema"]["schema"] == strict_schema(PlanV1)
    assert (done.input_tokens, done.output_tokens) == (900, 120)
    assert PlanV1.model_validate_json(done.text).tasks[0].capability == "bags"


def test_the_time_limit_goes_with_the_request():
    seen = []

    def handler(request):
        seen.append(request.extensions["timeout"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    client(handler).generate("m", "s", "p", 0.0, None, 12.5)
    assert seen[0]["read"] == 12.5


@pytest.mark.parametrize("code, kind", [(429, MinuteFull), (503, ProviderBusy), (500, ProviderBusy),
                                        (504, ProviderTimeout)])
def test_busy_and_timeout_answers(code, kind):
    with pytest.raises(kind) as caught:
        client(lambda request: httpx.Response(code, text="slow down")).generate("m", "s", "p", 0.0, None, 5)
    assert caught.type is kind


def groq_429(window: str, headers=None):
    message = (f"Rate limit reached for model `openai/gpt-oss-120b` in organization `org_x` service tier `on_demand` "
               f"on {window}: Limit 200000, Used 199500, Requested 900. Please try again in 7m12.5s.")
    return lambda request: httpx.Response(429, headers=headers or {}, json={"error": {
        "message": message, "type": "tokens", "code": "rate_limit_exceeded"}})


def test_a_429_naming_the_day_means_the_models_quota_is_used_up():
    with pytest.raises(QuotaUsedUp) as caught:
        client(groq_429("tokens per day (TPD)", {"retry-after": "433"})).generate("m", "s", "p", 0.0, None, 5)
    assert caught.value.retry_s == 433.0 and "[per day]" in str(caught.value)
    with pytest.raises(QuotaUsedUp) as caught:
        client(groq_429("requests per day (RPD)")).generate("m", "s", "p", 0.0, None, 5)
    assert caught.value.retry_s is None


def test_a_429_naming_the_minute_says_when_the_model_has_room_again():
    with pytest.raises(MinuteFull) as caught:
        client(groq_429("tokens per minute (TPM)", {"retry-after": "7"})).generate("m", "s", "p", 0.0, None, 5)
    assert caught.value.retry_s == 7.0 and "[per minute]" in str(caught.value)
    with pytest.raises(MinuteFull) as caught:
        client(groq_429("requests per minute (RPM)")).generate("m", "s", "p", 0.0, None, 5)
    assert caught.value.retry_s is None


def test_a_refused_request_is_an_error_not_busy():
    with pytest.raises(RuntimeError, match="groq: http 400"):
        client(lambda request: httpx.Response(400, text="bad schema")).generate("m", "s", "p", 0.0, PlanV1, 5)


def refused_for_its_shape(generation: str):
    return lambda request: httpx.Response(400, json={"error": {
        "message": "Generated JSON does not match the expected schema.", "type": "invalid_request_error",
        "code": "json_validate_failed", "failed_generation": generation}})


def test_an_answer_groq_refuses_for_its_shape_goes_to_the_routers_own_check():
    """seen 2026-11-13: gpt-oss wrote "done": "false"; groq refused it, and the call used to end there."""
    from pydantic import BaseModel

    class Turn(BaseModel):
        done: bool

    done = client(refused_for_its_shape('{"done": "false"}')).generate("m", "s", "p", 0.0, Turn, 5)
    assert Turn.model_validate_json(done.text).done is False


def test_a_wrong_answer_groq_refused_gets_the_routers_one_repair_try():
    from pydantic import BaseModel

    class Turn(BaseModel):
        done: bool

    answers = [refused_for_its_shape('{"done": "maybe"}'),
               lambda request: httpx.Response(200, json={"choices": [{"message": {"content": '{"done": true}'}}]})]
    groq = client(lambda request: answers.pop(0)(request))
    models = settings.load_models()
    r = ModelRouter(models, tracing.Tracer(tracing.make_provider(None)), {"google": lambda: groq, "groq": lambda: groq},
                    sleep=lambda s: None)
    assert r.structured("simulated_customer", "s", "p", Turn).done is True
    assert r.calls == 2  # the answer, then the repair try


def test_no_answer_in_time_is_a_timeout_and_no_connection_is_busy():
    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    def down(request):
        raise httpx.ConnectError("no route", request=request)

    with pytest.raises(ProviderTimeout):
        client(slow).generate("m", "s", "p", 0.0, None, 5)
    with pytest.raises(ProviderBusy) as caught:
        client(down).generate("m", "s", "p", 0.0, None, 5)
    assert not isinstance(caught.value, ProviderTimeout)


def nvidia(handler) -> NvidiaClient:
    return NvidiaClient("nvapi-test", http=httpx.Client(transport=httpx.MockTransport(handler)))


def test_nvidia_gets_the_same_strict_request_at_its_own_address_with_a_set_length():
    seen = []
    done = nvidia(answering(json.dumps(PLAN), seen)).generate("nvidia/nemotron", "sys", "prompt", 0.0, PlanV1, 45)
    (request,) = seen
    body = json.loads(request.content)
    assert request.url == NvidiaClient.URL and request.headers["Authorization"] == "Bearer nvapi-test"
    assert body["max_tokens"] == NvidiaClient.MAX_TOKENS
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["response_format"]["json_schema"]["schema"] == strict_schema(PlanV1)
    assert "max_tokens" not in GroqClient.body("m", "s", "p", 0.0, None)
    assert (done.input_tokens, done.output_tokens) == (900, 120)


def test_nvidia_errors_name_nvidia_and_a_bad_gateway_is_busy():
    with pytest.raises(ProviderBusy) as caught:
        nvidia(lambda request: httpx.Response(502, text="Upstream request failed.")).generate("m", "s", "p", 0.0,
                                                                                             None, 5)
    assert str(caught.value).startswith("nvidia: http 502")
    with pytest.raises(MinuteFull):
        nvidia(lambda request: httpx.Response(429, text="Too Many Requests")).generate("m", "s", "p", 0.0, None, 5)
    with pytest.raises(RuntimeError, match="nvidia: no job here sends photos"):
        nvidia(answering("{}", [])).generate("m", "s", "p", 0.0, None, 5, images=[b"x"])


def test_a_stream_from_groq_comes_whole():
    seen, finished = [], []
    pieces = list(client(answering("Hello.", seen)).stream("m", "s", "p", 0.3, finished.append, 20))
    assert pieces == ["Hello."] and finished[0].text == "Hello."


# from a busy groq to minimax at nvidia


class Busy:
    def __init__(self):
        self.models = []

    def generate(self, model, system, prompt, temperature, schema, timeout_s=None):
        self.models.append(model)
        raise ProviderBusy("ServerError: 503 UNAVAILABLE high demand")


class Answers:
    def __init__(self):
        self.models = []

    def generate(self, model, system, prompt, temperature, schema, timeout_s=None):
        self.models.append(model)
        return Completion(json.dumps(PLAN), 900, 120)


def test_a_busy_groq_sends_the_case_lead_to_minimax_at_nvidia_at_once():
    busy, answers, waits = Busy(), Answers(), []  # the fakes: one always busy, one that answers
    r = ModelRouter(settings.load_models(), tracing.Tracer(tracing.make_provider(None)),
                    {"groq": lambda: busy, "nvidia": lambda: answers}, sleep=waits.append)
    plan = r.structured("case_lead", "s", "p", PlanV1)
    assert plan.tasks[0].capability == "bags"
    assert (busy.models, answers.models, waits, r.fallbacks) == (
        ["openai/gpt-oss-120b"], ["minimaxai/minimax-m3.1-flash"], [], 1)


def test_a_busy_groq_and_nvidia_send_the_case_lead_down_googles_chain():
    busy, answers = Busy(), Answers()
    r = ModelRouter(settings.load_models(), tracing.Tracer(tracing.make_provider(None)),
                    {"groq": lambda: busy, "nvidia": lambda: busy, "google": lambda: answers}, sleep=lambda s: None)
    assert r.structured("case_lead", "s", "p", PlanV1).tasks[0].capability == "bags"
    assert busy.models == ["openai/gpt-oss-120b", "minimaxai/minimax-m3.1-flash"]
    assert answers.models == ["gemini-3.5-flash-lite"]


def test_with_no_groq_key_the_case_lead_gives_no_plan_and_says_why(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    google = Busy()
    providers = {**provider_clients(settings.load_models()), "google": lambda: google}
    r = ModelRouter(settings.load_models(), tracing.Tracer(tracing.make_provider(None)), providers,
                    sleep=lambda s: None)
    with pytest.raises(LLMUnavailable, match="GROQ_API_KEY is not set"):
        r.structured("case_lead", "s", "p", PlanV1)


def test_with_no_nvidia_key_a_busy_groq_leaves_the_case_lead_with_no_plan_and_says_why(monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    busy = Busy()
    providers = {**provider_clients(settings.load_models()), "groq": lambda: busy}
    r = ModelRouter(settings.load_models(), tracing.Tracer(tracing.make_provider(None)), providers,
                    sleep=lambda s: None)
    with pytest.raises(LLMUnavailable, match="NVIDIA_API_KEY is not set"):
        r.structured("case_lead", "s", "p", PlanV1)


def test_the_case_lead_is_groqs_gpt_oss_120b_and_its_fallback_minimax_at_nvidia():
    for name in ("case_lead", "reconciler_complex", "resolution_planner_complex"):
        job = settings.load_models().job(name)
        assert (job.provider, job.model, job.fallback_provider, job.fallback) == (
            "groq", "openai/gpt-oss-120b", "nvidia", "minimaxai/minimax-m3.1-flash")
        assert job.chain[0] == ("google", "gemini-3.5-flash-lite")
    assert settings.load_models().job("reconciler_complex").total_s == 40
    assert settings.load_models().key_envs["groq"] == "GROQ_API_KEY"


def test_a_fallback_provider_models_toml_does_not_list_is_refused():
    text = ('[providers.google]\nkey_env = "K"\n[jobs.x]\nprovider = "google"\nmodel = "m"\n'
            'fallback_provider = "nowhere"\nfallback = "n"\n')
    with pytest.raises(ValueError, match="nowhere"):
        settings.load_models(text)
