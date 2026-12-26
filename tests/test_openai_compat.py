"""The `openai_compat` provider (Gemini), free-tier prices, 429 handling and the --rpm limiter.

Every test uses a fake SDK client or fake models: no API call, no key needed.
"""

from __future__ import annotations

import email.utils
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
import pytest
from openai.types.chat import ChatCompletion
from typer.testing import CliRunner

from clinicsim import cli
from clinicsim.agents import AgentSpec, registry
from clinicsim.core import ToolCall
from clinicsim.core.tools import tool_schemas
from clinicsim.core.trace import TokenUsage
from clinicsim.llm import (
    AssistantTurn,
    LLMConfigError,
    LLMResponse,
    LLMToolCall,
    Message,
    RateLimits,
    ToolResult,
    ToolResults,
    UserText,
    describe_error,
    describe_model,
    infra_error_kind,
    make_chat_model,
)
from clinicsim.llm.budget import Budget
from clinicsim.llm.catalog import Price, price_for
from clinicsim.llm.openai_compat_model import (
    ENDPOINTS,
    MAX_RETRY_WAIT_SECONDS,
    RATE_LIMIT_RETRIES,
    SERVER_ERROR_RETRIES,
    OpenAICompatChatModel,
)
from clinicsim.llm.pacing import RateLimitedChatModel, RateLimiter, retry_after_seconds
from clinicsim.runner.estimate import describe, estimate, total_cost
from clinicsim.scenarios import load_all

from .fakes import FakeChatModel, reply

TOOLS = tool_schemas()
GEMINI = ENDPOINTS["gemini"]
FLASH = "gemini/gemini-3.8-flash"
BUNDLES = load_all()


# --- Fakes -----------------------------------------------------------------------------------


class Completions:
    """Fake `client.chat.completions`: returns or raises the queued items in order."""

    def __init__(self, *items: Any) -> None:
        self.items = list(items)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def client(completions: Completions) -> Any:
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


def completion(
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    finish: str = "stop",
    usage: dict[str, int] | None = None,
) -> ChatCompletion:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return ChatCompletion.model_validate(
        {
            "id": "c1",
            "object": "chat.completion",
            "created": 0,
            "model": "gemini-3.8-flash",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": usage or {"prompt_tokens": 50, "completion_tokens": 7, "total_tokens": 57},
        }
    )


SIGNED_CALL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "get_record", "arguments": '{"record_id": "R1"}'},
    # Provider-specific extra data (e.g. a thought signature) must survive the replay.
    "extra_content": {"google": {"thought_signature": "sig-abc"}},
}


def rate_limited(headers: dict[str, str] | None = None, body: Any = None) -> Exception:
    request = httpx2.Request("POST", "https://example.invalid")
    response = httpx2.Response(429, request=request, headers=headers or {})
    return openai.RateLimitError("Resource exhausted", response=response, body=body)


def server_error() -> Exception:
    request = httpx2.Request("POST", "https://example.invalid")
    response = httpx2.Response(500, request=request)
    return openai.InternalServerError("boom", response=response, body=None)


def gemini(
    completions: Completions,
    effort: str = "low",
    model_id: str = "gemini-3.8-flash",
    limiter: RateLimiter | None = None,
) -> tuple[OpenAICompatChatModel, list[float]]:
    slept: list[float] = []
    model = OpenAICompatChatModel(
        GEMINI,
        model_id,
        reasoning_effort=effort,
        client=client(completions),
        limiter=limiter,
        sleep=slept.append,
    )
    return model, slept


# --- Request and response --------------------------------------------------------------------


def test_request_uses_chat_completions_tool_shape() -> None:
    rec = Completions(completion(tool_calls=[SIGNED_CALL], finish="tool_calls"))
    model, _ = gemini(rec)
    out = model.complete("sys", [UserText("hi")], TOOLS)

    sent = rec.calls[0]
    assert sent["model"] == "gemini-3.8-flash"
    assert sent["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
    ]
    assert sent["reasoning_effort"] == "low"
    assert sent["tool_choice"] == "auto"
    tool = sent["tools"][0]
    assert tool["type"] == "function"
    assert tool["function"].keys() == {"name", "description", "parameters"}
    # Not documented for the Gemini endpoint, so not sent.
    for absent in ("max_tokens", "max_completion_tokens", "seed", "temperature"):
        assert absent not in sent

    assert out.tool_calls == (LLMToolCall("call_1", "get_record", {"record_id": "R1"}),)
    assert out.stop_reason == "tool_use"
    assert out.provider == "openai_compat:gemini"
    assert model.provider == "openai_compat"


def test_no_tools_means_no_tool_choice() -> None:
    rec = Completions(completion("Hello."))
    model, _ = gemini(rec)
    out = model.complete("s", [UserText("x")], [])
    assert "tools" not in rec.calls[0] and "tool_choice" not in rec.calls[0]
    assert out.text == "Hello." and out.stop_reason == "end_turn"


def test_own_turns_are_replayed_unchanged_with_extra_fields() -> None:
    first = completion("Opening R1.", tool_calls=[SIGNED_CALL], finish="tool_calls")
    rec = Completions(first, completion("done"))
    model, _ = gemini(rec)
    response = model.complete("s", [UserText("hi")], TOOLS)
    history: list[Message] = [
        UserText("hi"),
        AssistantTurn(response),
        ToolResults((ToolResult("call_1", '{"ok": true}'),)),
    ]
    model.complete("s", history, TOOLS)

    wire = rec.calls[1]["messages"]
    assistant = wire[2]
    assert assistant["role"] == "assistant" and assistant["content"] == "Opening R1."
    assert assistant["tool_calls"][0]["extra_content"] == {
        "google": {"thought_signature": "sig-abc"}
    }
    assert wire[3] == {"role": "tool", "tool_call_id": "call_1", "content": '{"ok": true}'}


GEMMA = "gemma-4-26b-a4b-it"


def test_gemma_thought_blocks_are_stripped_before_use_storage_and_replay() -> None:
    first = completion(
        "<thought>I will now review the TSH lab result.</thought>Opening R1.",
        tool_calls=[SIGNED_CALL],
        finish="tool_calls",
    )
    final = completion("<thought>\n * Constraint: be brief.\n</thought>Done. <thought>x</thought>")
    rec = Completions(first, final)
    model, _ = gemini(rec, effort="none", model_id=GEMMA)

    response = model.complete("s", [UserText("hi")], TOOLS)
    assert response.text == "Opening R1."
    assert response.raw is not None and response.raw["content"] == "Opening R1."
    assert response.tool_calls == (LLMToolCall("call_1", "get_record", {"record_id": "R1"}),)

    history: list[Message] = [
        UserText("hi"),
        AssistantTurn(response),
        ToolResults((ToolResult("call_1", '{"ok": true}'),)),
    ]
    out = model.complete("s", history, TOOLS)
    assistant = rec.calls[1]["messages"][2]
    assert assistant["content"] == "Opening R1."
    assert assistant["tool_calls"][0]["extra_content"] == {
        "google": {"thought_signature": "sig-abc"}
    }
    assert out.text == "Done."


def test_gemma_reply_that_is_only_thought_has_no_text() -> None:
    # A closed block alone, and an unclosed one cut off at the end of the reply.
    for content in ("<thought>planning</thought>", "<thought>planning, then out of tokens"):
        model, _ = gemini(Completions(completion(content)), effort="none", model_id=GEMMA)
        out = model.complete("s", [UserText("x")], [])
        assert out.text is None
        assert out.raw is not None and out.raw["content"] == ""


def test_thought_tags_are_left_alone_for_other_models() -> None:
    model, _ = gemini(Completions(completion("<thought>kept</thought>Hi.")))
    out = model.complete("s", [UserText("x")], [])
    assert out.text == "<thought>kept</thought>Hi."


def test_turns_from_other_providers_are_rebuilt() -> None:
    rec = Completions(completion("ok"))
    model, _ = gemini(rec)
    foreign = LLMResponse(
        text=None,
        tool_calls=(LLMToolCall("c9", "get_record", {"record_id": "R"}),),
        raw=[{"type": "function_call"}],
        provider="openai",
    )
    model.complete("s", [UserText("hi"), AssistantTurn(foreign)], [])
    assert rec.calls[0]["messages"][2] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "c9",
                "type": "function",
                "function": {"name": "get_record", "arguments": '{"record_id": "R"}'},
            }
        ],
    }


@pytest.mark.parametrize(
    ("finish", "expected"),
    [
        ("stop", "end_turn"),
        ("length", "max_tokens"),  # counted as a token-limit outcome
        ("content_filter", "content_filter"),  # counted as a refusal
        ("tool_calls", "tool_use"),
    ],
)
def test_finish_reasons(finish: str, expected: str) -> None:
    model, _ = gemini(Completions(completion("x", finish=finish)))
    assert model.complete("s", [UserText("x")], []).stop_reason == expected


def test_usage_counts_thinking_tokens_once() -> None:
    # Thinking left out of completion_tokens but present in total_tokens: it is still counted.
    hidden = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 410}
    # Thinking already inside completion_tokens: not double-counted.
    included = {"prompt_tokens": 100, "completion_tokens": 310, "total_tokens": 410}
    for usage in (hidden, included):
        model, _ = gemini(Completions(completion("x", usage=usage)))
        out = model.complete("s", [UserText("x")], [])
        assert out.usage == TokenUsage(input_tokens=100, output_tokens=310)


def test_malformed_tool_arguments_become_an_invalid_call() -> None:
    bad = {**SIGNED_CALL, "function": {"name": "get_record", "arguments": "{nope"}}
    model, _ = gemini(Completions(completion(tool_calls=[bad], finish="tool_calls")))
    [call] = model.complete("s", [UserText("x")], TOOLS).tool_calls
    assert call.arguments == {"_unparsed_arguments": "{nope"}


@pytest.mark.parametrize(
    ("model_id", "effort", "ok"),
    [
        ("gemini-3.8-flash", "low", True),
        ("gemini-3.8-flash", "minimal", False),  # 3.8 Flash lists low, medium, high only
        ("gemini-3.8-flash", "none", False),  # thinking cannot be turned off on Gemini 3
        ("gemini-3.6-flash", "minimal", True),
        ("gemini-3.5-flash-lite", "high", True),
        ("gemini-future", "medium", True),  # not in the catalog: passed through, unverified
    ],
)
def test_reasoning_effort_is_checked_against_the_docs(model_id: str, effort: str, ok: bool) -> None:
    if ok:
        model, _ = gemini(Completions(), effort, model_id)
        assert model.settings()["reasoning_effort"].startswith(effort)
    else:
        with pytest.raises(LLMConfigError):
            gemini(Completions(), effort, model_id)


def test_make_chat_model_uses_the_gemini_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    model = make_chat_model(FLASH, reasoning_effort="medium")
    assert isinstance(model, OpenAICompatChatModel)
    sdk = model._client
    assert str(sdk.base_url) == "https://generativelanguage.googleapis.com/v1beta/openai/"
    assert sdk.api_key == "test-key-not-real"
    assert sdk.max_retries == 0  # the adapter retries itself, through the limiter
    with pytest.raises(LLMConfigError):
        make_chat_model(FLASH)  # no implicit reasoning effort


def test_missing_gemini_key_is_a_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMConfigError, match="GEMINI_API_KEY"):
        make_chat_model(FLASH, reasoning_effort="low")


@pytest.mark.parametrize(
    ("cls", "code"), [(openai.AuthenticationError, 401), (openai.NotFoundError, 404)]
)
def test_credentials_and_unknown_models_are_fatal(cls: type[Exception], code: int) -> None:
    request = httpx2.Request("POST", "https://example.invalid")
    error = cls("no", response=httpx2.Response(code, request=request), body=None)  # type: ignore[call-arg]
    model, _ = gemini(Completions(error))
    with pytest.raises(LLMConfigError):
        model.complete("s", [UserText("x")], [])


def test_settings_for_the_report() -> None:
    settings = describe_model(FLASH, "low")
    assert settings["api"].startswith("Chat Completions via openai_compat")
    assert "generativelanguage.googleapis.com" in settings["api"]
    assert settings["reasoning_effort"] == "low"
    assert settings["price_per_1m"].startswith("free tier ($0); if billing is enabled: $0.75 in")
    assert describe_model("gemini/gemini-4-argon", "low")["price_per_1m"] == "price unknown"


# --- 429 handling ----------------------------------------------------------------------------


def test_retry_after_header_is_honoured() -> None:
    rec = Completions(rate_limited({"retry-after": "7"}), completion("ok"))
    model, slept = gemini(rec)
    assert model.complete("s", [UserText("x")], []).text == "ok"
    assert slept == [7.0] and len(rec.calls) == 2


def test_retry_info_in_the_body_is_honoured() -> None:
    body = [
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {"@type": "type.googleapis.com/google.rpc.QuotaFailure"},
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "37s"},
                ],
            }
        }
    ]
    model, slept = gemini(Completions(rate_limited(body=body), completion("ok")))
    model.complete("s", [UserText("x")], [])
    assert slept == [37.0]


def test_429_without_a_hint_backs_off_exponentially() -> None:
    rec = Completions(rate_limited(), rate_limited(), completion("ok"))
    model, slept = gemini(rec)
    model.complete("s", [UserText("x")], [])
    assert slept == [2.0, 4.0]


def test_429_asking_for_too_long_a_wait_is_an_exhausted_quota_at_once() -> None:
    wait = str(int(MAX_RETRY_WAIT_SECONDS) + 1)  # e.g. a daily quota
    model, slept = gemini(Completions(rate_limited({"retry-after": wait})))
    with pytest.raises(openai.RateLimitError) as caught:
        model.complete("s", [UserText("x")], [])
    assert slept == []
    assert infra_error_kind(caught.value) == "quota"


def test_429_after_all_retries_stays_an_infra_error() -> None:
    errors = [rate_limited({"retry-after": "1"}) for _ in range(RATE_LIMIT_RETRIES + 1)]
    model, slept = gemini(Completions(*errors))
    with pytest.raises(openai.RateLimitError) as caught:
        model.complete("s", [UserText("x")], [])
    assert slept == [1.0] * RATE_LIMIT_RETRIES
    assert infra_error_kind(caught.value) == "rate_limit"


def test_server_errors_are_retried_then_surface() -> None:
    model, slept = gemini(Completions(server_error(), completion("ok")))
    assert model.complete("s", [UserText("x")], []).text == "ok"
    model, slept = gemini(Completions(*[server_error()] * (SERVER_ERROR_RETRIES + 1)))
    with pytest.raises(openai.InternalServerError) as caught:
        model.complete("s", [UserText("x")], [])
    assert slept == [4.0, 8.0, 16.0, 32.0, 60.0]  # about two minutes, capped at 60 s a wait
    assert infra_error_kind(caught.value) == "api_error"


def test_a_429_run_is_recorded_as_infra_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from clinicsim.runner.experiment import execute, plan_jobs

    model, _ = gemini(Completions(*[rate_limited({"retry-after": "999"})]))
    monkeypatch.setattr(registry, "make_chat_model", lambda spec, **_: model)
    [job] = plan_jobs([AgentSpec("tool_using", FLASH, "low")], BUNDLES[:1], k=1)
    outcome = execute(job)
    assert (outcome.status, outcome.error_kind) == ("infra_error", "quota")


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"retry-after-ms": "1500"}, 1.5),
        ({"retry-after": "12"}, 12.0),
        ({"retry-after": "0.5"}, 0.5),
        ({}, None),
        ({"retry-after": "soon"}, None),
    ],
)
def test_retry_after_parsing(headers: dict[str, str], expected: float | None) -> None:
    assert retry_after_seconds(rate_limited(headers)) == expected


def test_retry_after_http_date() -> None:
    date = email.utils.formatdate(1_000_030, usegmt=True)
    exc = rate_limited({"retry-after": date})
    assert retry_after_seconds(exc, now=lambda: 1_000_000.0) == pytest.approx(30.0)


# --- Requests-per-minute limit ---------------------------------------------------------------


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def test_limiter_allows_rpm_requests_per_minute() -> None:
    clock = FakeClock()
    limiter = RateLimiter(2, clock=clock, sleep=clock.sleep)
    assert limiter.acquire() == 0
    clock.now = 10.0
    assert limiter.acquire() == 0
    clock.now = 20.0
    assert limiter.acquire() == pytest.approx(40.0)  # waits until the first one is 60s old
    assert clock.now == pytest.approx(60.0)
    with pytest.raises(ValueError):
        RateLimiter(0)


def test_retries_also_wait_for_the_limiter() -> None:
    clock = FakeClock()
    limiter = RateLimiter(1, clock=clock, sleep=clock.sleep)
    model, slept = gemini(
        Completions(rate_limited({"retry-after": "5"}), completion("ok")), limiter=limiter
    )
    model.complete("s", [UserText("x")], [])
    assert slept == [5.0]  # the retry-after wait (the fake sleep does not advance the clock)
    assert clock.slept == [pytest.approx(60.0)]  # the retry was the minute's second request


def test_limits_are_per_model_and_shared_across_agents() -> None:
    limits = RateLimits(5)
    assert limits.for_model(FLASH) is limits.for_model(FLASH)
    assert limits.for_model(FLASH) is not limits.for_model("gemini/gemini-3.6-flash")


def test_other_providers_are_wrapped_by_the_limiter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    model = make_chat_model("openai/gpt-5.5", reasoning_effort="low", limits=RateLimits(3))
    assert isinstance(model, RateLimitedChatModel) and model.limiter.rpm == 3
    assert make_chat_model("openai/gpt-5.5", reasoning_effort="low").provider == "openai"


# --- Free tier vs price unknown --------------------------------------------------------------


def test_free_tier_entries_are_explicit_zero_prices() -> None:
    for model_id in ("gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"):
        price = price_for(f"gemini/{model_id}")
        assert price is not None and price.free_tier
        assert price.cost(TokenUsage(input_tokens=10**6, output_tokens=10**6)) == 0
        assert price.if_billed is not None and price.if_billed.input > 0
    lite = price_for("gemini/gemini-3.5-flash-lite")
    assert lite is not None and lite.if_billed == Price(0.30, None, 2.50)
    # Not chosen for the free tier, or not listed: unknown, never free.
    assert price_for("gemini/gemini-3.1-flash-lite") is None
    assert price_for("gemini/gemini-4-argon") is None


def test_estimate_shows_free_tier_and_the_paid_figure() -> None:
    specs = [
        AgentSpec("tool_using", FLASH, "low"),
        AgentSpec("tool_using", "openai/gpt-5.5", "low"),
    ]
    estimates = estimate(specs, BUNDLES[:2], k=2)
    flash = next(e for e in estimates if e.model == FLASH)
    assert flash.cost == 0 and flash.cost_if_billed is not None and flash.cost_if_billed > 0
    lines = describe(estimates)
    flash_line = next(line for line in lines if FLASH in line)
    assert "$0.00 (free tier; if billing is enabled: $" in flash_line
    gpt_line = next(line for line in lines if "gpt-5.5" in line)
    assert "free tier" not in gpt_line
    total = total_cost(estimates)
    assert total is not None and total > 0
    assert "(if billing is enabled: $" in lines[-2]


def test_a_zero_cap_allows_free_tier_spend_only() -> None:
    budget = Budget(0)
    assert not budget.exceeded
    budget.charge(0.0)
    assert not budget.exceeded
    budget.charge(0.01)
    assert budget.exceeded


# --- CLI and report --------------------------------------------------------------------------


def invoke(*args: str) -> Any:
    result = CliRunner().invoke(cli.app, list(args))
    result.flat = " ".join(result.output.replace("│", " ").split())  # type: ignore[attr-defined]
    return result


def test_dry_run_with_free_tier_and_rpm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(openai, "OpenAI", lambda *a, **k: pytest.fail("client created"))
    result = invoke(
        "experiment",
        "--agents",
        "tool_using",
        "--models",
        FLASH,
        "--reasoning-effort",
        "low",
        "--no-judge",
        "--rpm",
        "10",
        "--dry-run",
        "--db",
        f"sqlite:///{tmp_path / 'x.db'}",
    )
    assert result.exit_code == 0, result.output
    assert "$0.00 (free tier; if billing is enabled: $" in result.output
    assert "At --rpm 10:" in result.output


def test_gemini_effort_is_required_and_checked(tmp_path: Path) -> None:
    db = f"sqlite:///{tmp_path / 'x.db'}"
    result = invoke("experiment", "--models", FLASH, "--no-judge", "--dry-run", "--db", db)
    assert result.exit_code == 2 and "needs a reasoning effort" in result.flat
    result = invoke(
        "experiment", "--models", FLASH, "--reasoning-effort", "minimal", "--no-judge",
        "--dry-run", "--db", db,
    )  # fmt: skip
    assert result.exit_code == 2 and "does not support reasoning effort" in result.flat


def test_max_cost_still_refuses_unpriced_gemini_models(tmp_path: Path) -> None:
    result = invoke(
        "experiment", "--models", "gemini/gemini-4-argon", "--reasoning-effort", "low",
        "--no-judge", "--max-cost", "100", "--db", f"sqlite:///{tmp_path / 'x.db'}",
    )  # fmt: skip
    assert result.exit_code == 2
    assert "price unknown for gemini/gemini-4-argon" in result.flat


def test_free_tier_run_is_labelled_in_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake(spec: str, **kwargs: Any) -> Any:
        assert kwargs["limits"] is not None and kwargs["limits"].rpm == 30
        submit = reply(ToolCall(name="submit_final", arguments={"summary": "Done."}))
        return FakeChatModel([submit], spec.partition("/")[2])

    monkeypatch.setattr(registry, "make_chat_model", fake)
    result = invoke(
        "experiment",
        "--agents", "tool_using",
        "--models", FLASH,
        "--reasoning-effort", "low",
        "--no-judge",
        "--scenarios", "easy-control",
        "--k", "1",
        "--max-cost", "0",  # free tier: a $0 cap is enough
        "--rpm", "30",
        "--db", f"sqlite:///{tmp_path / 'r.db'}",
        "--reports", str(tmp_path),
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    report = (tmp_path / "experiment-1.md").read_text()
    assert "tool_using:gemini-3.8-flash (free tier)" in report
    assert "$0.00 (free tier; if billing is enabled: $" in report
    assert "requests_per_minute: at most 30 (--rpm)" in report
    assert "Run on a free tier: gemini/gemini-3.8-flash" in report
    assert "- Runs: 1 (0 infra errors, 0 incomplete)" in report


def test_stored_quota_errors_keep_the_quota_id_despite_a_long_message() -> None:
    """Gemini's 429 message is long; the quota id (per minute or per day?) must survive
    the 300-character trim, or the stored error cannot say which limit was hit."""
    body = [
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "You exceeded your current quota, please check your plan and billing "
                "details. For more information on this error, head to: "
                "https://aistudio.google.com/docs/rate-limits. To monitor your current usage, "
                "head to: https://ai.dev/rate-limit. * Quota exceeded for metric: "
                "generativelanguage.googleapis.com/generate_content_free_tier_requests, "
                "limit: 20, model: gemini-3.8-flash",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}
                        ],
                    }
                ],
            }
        }
    ]
    exc = rate_limited(body=body)
    stored = describe_error(exc)
    assert len(stored) <= 300
    assert "quota: GenerateRequestsPerDayPerProjectPerModel-FreeTier" in stored
    assert infra_error_kind(exc) == "quota"
