"""what the model router's tests share: a job that uses every option at once (a fallback at another provider, then a
chain, all within one long limit), and a nested answer shape. neither is part of hivemind: the router must handle both,
whatever jobs models.toml holds today."""

from importlib import resources

from pydantic import BaseModel, Field

from hivemind_agents import settings

BIG_JOB = """
[jobs.big_job]
provider = "groq"
model = "openai/gpt-oss-120b"
timeout_s = 45
total_s = 45
retry_timeouts = false
fallback_provider = "nvidia"
fallback = "minimaxai/minimax-m3.1-flash"
chain = "lite"
"""


def with_a_big_job() -> settings.ModelSettings:
    """models.toml and the big job."""
    return settings.load_models((resources.files("hivemind_agents") / "models.toml").read_text(encoding="utf-8")
                                + BIG_JOB)


class Params(BaseModel):
    order_id: str | None = None
    code: str | None = None


class Step(BaseModel):
    name: str = Field(max_length=40)
    params: Params = Params()
    after: list[str] = Field(default_factory=list, max_length=6)


class Steps(BaseModel):
    steps: list[Step] = Field(default_factory=list, max_length=12)
    summary: str = Field(default="", max_length=200)


STEPS = {"steps": [{"name": "bags", "params": {"order_id": None, "code": None}, "after": []}], "summary": "short"}
