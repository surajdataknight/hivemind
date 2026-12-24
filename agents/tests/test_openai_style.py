"""any service that speaks openai-style chat completions, set in models.toml with its address, its key and how it takes
an answer in a shape. offline: a fake http transport, no request leaves the machine."""

import json

import httpx
import pytest

from hivemind_agents import settings, tracing
from hivemind_agents.llm import (MinuteFull, ModelRouter, OpenAIClient, ProviderBusy, QuotaUsedUp, json_part,
                                 provider_clients)
from router_shapes import STEPS, Steps


def models(provider: str = "", job: str = "") -> settings.ModelSettings:
    return settings.load_models(f"""
[providers.acme]
kind = "openai"
key_env = "ACME_API_KEY"
base_url = "https://api.acme.example/v1/"
{provider}

[jobs.big_job]
provider = "acme"
model = "acme-large"
{job}
""")


def client(handler, answers: str = "json_schema", max_tokens: int | None = None) -> OpenAIClient:
    found = models(f'answers = "{answers}"' + (f"\nmax_tokens = {max_tokens}" if max_tokens else ""))
    return OpenAIClient(found.providers["acme"], "k-test", http=httpx.Client(transport=httpx.MockTransport(handler)))


def answering(text: str, status: int = 200, seen: list | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        if status != 200:
            return httpx.Response(status, text=text)
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}],
                                         "usage": {"prompt_tokens": 120, "completion_tokens": 30}})
    return handler


# the settings


def test_a_provider_of_kind_openai_has_its_address_its_key_and_its_answer_shape():
    found = models('answers = "plain"\nmax_tokens = 4096')
    acme = found.providers["acme"]
    assert (acme.kind, acme.base_url, acme.answers, acme.max_tokens) == (
        "openai", "https://api.acme.example/v1/", "plain", 4096)
    assert found.key_envs["acme"] == "ACME_API_KEY"
    assert settings.load_models().providers["groq"].kind == "groq"  # the listed ones keep their own clients


@pytest.mark.parametrize("row, says", [
    ('kind = "openai"\nkey_env = "K"\nbase_url = "http://api.acme.example/v1"', "https address"),
    ('kind = "openai"\nkey_env = "K"', "https address"),
    ('key_env = "K"\nbase_url = "https://api.acme.example/v1"', "needs a kind"),
    ('kind = "openai"\nbase_url = "https://api.acme.example/v1"', "needs key_env"),
    ('kind = "openai"\nkey_env = "K"\nbase_url = "https://a.example/v1"\nanswers = "xml"', "answers"),
    ('kind = "openai"\nkey_env = "K"\nbase_url = "https://a.example/v1"\nmax_tokens = 0', "max_tokens"),
    ('kind = "groq"\nkey_env = "K"\nbase_url = "https://a.example/v1"', "takes no base_url"),
])
def test_a_provider_set_wrong_is_refused_when_the_file_is_read(row, says):
    with pytest.raises(ValueError, match=says):
        settings.load_models(f"[providers.acme]\n{row}\n")


def test_plain_http_is_taken_only_on_this_machine():
    found = settings.load_models('[providers.local]\nkind = "openai"\nkey_env = "K"\n'
                                 'base_url = "http://127.0.0.1:11434/v1"\n')
    assert found.providers["local"].base_url == "http://127.0.0.1:11434/v1"


def test_the_client_is_made_from_the_settings_with_its_key(monkeypatch):
    monkeypatch.setenv("ACME_API_KEY", "k-from-env")
    made = provider_clients(models())["acme"]()
    assert isinstance(made, OpenAIClient) and made.URL == "https://api.acme.example/v1/chat/completions"
    assert made._auth == {"Authorization": "Bearer k-from-env"}


# the request


def test_a_strict_shape_goes_as_a_json_schema():
    body = client(answering("{}")).body("m", "the rules", "the case", 0.0, Steps)
    assert body["response_format"]["type"] == "json_schema" and body["response_format"]["json_schema"]["strict"]
    assert body["messages"][0]["content"] == "the rules" and "max_tokens" not in body


@pytest.mark.parametrize("answers, format_", [("json_object", {"type": "json_object"}), ("plain", None)])
def test_without_a_schema_the_shape_goes_in_the_instructions(answers, format_):
    body = client(answering("{}"), answers, max_tokens=2048).body("m", "the rules", "the case", 0.0, Steps)
    assert body.get("response_format") == format_ and body["max_tokens"] == 2048
    system = body["messages"][0]["content"]
    assert system.startswith("the rules\n\nAnswer with one JSON object") and '"summary"' in system
    assert "maxLength" not in system  # the limits the router checks itself stay out


def test_text_alone_has_no_shape_words():
    body = client(answering("hi"), "plain").body("m", "the rules", "the case", 0.0, None)
    assert body["messages"][0]["content"] == "the rules" and "response_format" not in body


def test_a_photo_goes_as_an_image_part():
    body = client(answering("{}")).body("m", "s", "which line?", 0.0, None, images=[(b"\xff\xd8jpeg", "image/jpeg")])
    text, image = body["messages"][1]["content"]
    assert text == {"type": "text", "text": "which line?"}
    assert image["image_url"]["url"].startswith("data:image/jpeg;base64,/9hqcGVn")


# the answer


@pytest.mark.parametrize("said", [
    json.dumps(STEPS),
    "```json\n" + json.dumps(STEPS) + "\n```",
    "<think>the bags first</think>\n" + json.dumps(STEPS),
    "Here it is: " + json.dumps(STEPS) + " Hope it helps.",
])
def test_the_json_is_taken_out_of_a_wrapped_answer(said):
    assert json.loads(json_part(said)) == STEPS


def test_a_plain_answer_reaches_the_router_as_a_checked_shape():
    seen: list = []
    acme = client(answering("```json\n" + json.dumps(STEPS) + "\n```", seen=seen), "plain")
    router = ModelRouter(models(), tracing.Tracer(tracing.make_provider(None)), {"acme": lambda: acme},
                         sleep=lambda s: None)
    answer = router.structured("big_job", "s", "p", Steps)
    assert answer.steps[0].name == "bags" and router.tokens == 150
    assert str(seen[0].url) == "https://api.acme.example/v1/chat/completions"
    assert seen[0].headers["Authorization"] == "Bearer k-test"


def test_a_strict_answer_is_left_as_it_came():
    done = client(answering("  " + json.dumps(STEPS))).generate("m", "s", "p", 0.0, Steps, 10.0)
    assert done.text == "  " + json.dumps(STEPS) and (done.input_tokens, done.output_tokens) == (120, 30)


@pytest.mark.parametrize("status, text, raised", [
    (402, '{"error": {"message": "Insufficient Balance"}}', QuotaUsedUp),
    (429, '{"error": {"code": "insufficient_quota", "message": "You exceeded your current quota"}}', QuotaUsedUp),
    (429, '{"error": {"message": "Rate limit reached for requests per min (RPM)"}}', MinuteFull),
    (503, "overloaded", ProviderBusy),
])
def test_a_used_up_balance_is_not_today_and_a_full_minute_is_only_the_minute(status, text, raised):
    with pytest.raises(raised):
        client(answering(text, status)).generate("m", "s", "p", 0.0, Steps, 10.0)
