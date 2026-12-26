"""Groq and Ollama through the `openai_compat` provider.

Every test uses a fake SDK client or fake models: no API call, no key, no Ollama server.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx2
import openai
import pytest
from sqlmodel import Session
from typer.testing import CliRunner

from clinicsim import cli
from clinicsim.agents import AgentSpec, registry
from clinicsim.core import ToolCall
from clinicsim.core.tools import tool_schemas
from clinicsim.core.trace import TokenUsage
from clinicsim.llm import (
    AssistantTurn,
    LLMConfigError,
    UserText,
    describe_model,
    infra_error_kind,
    make_chat_model,
)
from clinicsim.llm.catalog import Price, price_for, split_spec
from clinicsim.llm.errors import clean_error
from clinicsim.llm.openai_compat_model import (
    ENDPOINTS,
    SERVER_ERROR_RETRIES,
    OpenAICompatChatModel,
)
from clinicsim.runner.estimate import describe, estimate
from clinicsim.runner.experiment import CircuitBreaker, plan_jobs, run_jobs
from clinicsim.scenarios import load_all
from clinicsim.storage import list_runs, make_engine
from tests.fakes import handoff

from .fakes import FakeChatModel, reply
from .test_openai_compat import Completions, client, completion, rate_limited

TOOLS = tool_schemas()
BUNDLES = load_all()
GROQ = ENDPOINTS["groq"]
OLLAMA = ENDPOINTS["ollama"]
GPT_OSS = "groq/openai/gpt-oss-120b"
LOCAL = "ollama/qwen3:8b"


def groq(
    completions: Completions, effort: str = "low"
) -> tuple[OpenAICompatChatModel, list[float]]:
    slept: list[float] = []
    model = OpenAICompatChatModel(
        GROQ,
        "openai/gpt-oss-120b",
        reasoning_effort=effort,
        client=client(completions),
        sleep=slept.append,
    )
    return model, slept


def ollama(
    completions: Completions, effort: str | None = None
) -> tuple[OpenAICompatChatModel, list[float]]:
    slept: list[float] = []
    model = OpenAICompatChatModel(
        OLLAMA, "qwen3:8b", reasoning_effort=effort, client=client(completions), sleep=slept.append
    )
    return model, slept


def status_error(cls: type[openai.APIStatusError], code: int, **headers: str) -> Exception:
    request = httpx2.Request("POST", "https://example.invalid")
    response = httpx2.Response(code, request=request, headers=headers)
    return cls(f"Error code: {code}", response=response, body=None)


def refused() -> Exception:
    return openai.APIConnectionError(
        message="Connection error.", request=httpx2.Request("POST", OLLAMA.base_url)
    )


def invoke(*args: str) -> Any:
    result = CliRunner().invoke(cli.app, list(args))
    result.flat = " ".join(result.output.replace("│", " ").split())  # type: ignore[attr-defined]
    return result


# --- Model specs -----------------------------------------------------------------------------


def test_specs_split_on_the_first_slash_only() -> None:
    assert split_spec(GPT_OSS) == ("groq", "openai/gpt-oss-120b")
    assert split_spec(LOCAL) == ("ollama", "qwen3:8b")
    assert AgentSpec("tool_using", GPT_OSS, "low").label == "tool_using:openai/gpt-oss-120b"


# --- Groq ------------------------------------------------------------------------------------


def test_make_chat_model_uses_the_groq_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_testkeynotreal0123456789")
    model = make_chat_model(GPT_OSS, reasoning_effort="medium")
    assert isinstance(model, OpenAICompatChatModel)
    assert model.endpoint is GROQ and model.model_id == "openai/gpt-oss-120b"
    sdk = model._client
    assert str(sdk.base_url).rstrip("/") == "https://api.groq.com/openai/v1"
    assert sdk.api_key == "gsk_testkeynotreal0123456789"
    assert sdk.max_retries == 0


def test_missing_groq_key_is_a_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(LLMConfigError, match="GROQ_API_KEY"):
        make_chat_model(GPT_OSS, reasoning_effort="low")


@pytest.mark.parametrize(("effort", "ok"), [("low", True), ("high", True), ("minimal", False)])
def test_groq_effort_is_required_and_checked(effort: str, ok: bool) -> None:
    if ok:
        groq(Completions(), effort)
    else:
        with pytest.raises(LLMConfigError, match="low, medium, high"):
            groq(Completions(), effort)
    with pytest.raises(LLMConfigError, match="reasoning effort"):
        OpenAICompatChatModel(GROQ, "openai/gpt-oss-120b", reasoning_effort=None, client=object())


def test_groq_request_sends_the_full_model_id_tools_and_effort() -> None:
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_record", "arguments": '{"record_id": "R1"}'},
    }
    rec = Completions(completion(tool_calls=[call], finish="tool_calls"))
    model, _ = groq(rec, "high")
    response = model.complete("sys", [UserText("hi")], TOOLS)
    sent = rec.calls[0]
    assert sent["model"] == "openai/gpt-oss-120b"
    assert sent["reasoning_effort"] == "high"
    assert sent["tool_choice"] == "auto"
    assert sent["tools"][0]["type"] == "function"
    assert "parallel_tool_calls" not in sent and "n" not in sent and "logprobs" not in sent
    assert response.tool_calls[0].name == "get_record"
    assert response.provider == "openai_compat:groq"


def test_groq_reasoning_field_is_replayed_unchanged() -> None:
    first = completion(content="Checking.")
    first.choices[0].message.reasoning = "think think"  # type: ignore[attr-defined]
    rec = Completions(first, completion("done"))
    model, _ = groq(rec)
    response = model.complete("s", [UserText("a")], [])
    model.complete("s", [UserText("a"), AssistantTurn(response), UserText("b")], [])
    replayed = rec.calls[1]["messages"][2]
    assert replayed["reasoning"] == "think think" and replayed["content"] == "Checking."


def test_groq_retry_after_is_honoured_and_long_waits_are_a_quota() -> None:
    rec = Completions(rate_limited({"retry-after": "4"}), completion("ok"))
    model, slept = groq(rec)
    assert model.complete("s", [UserText("x")], []).text == "ok"
    assert slept == [4.0]

    daily = rate_limited({"retry-after": "3600"})
    model, slept = groq(Completions(daily))
    with pytest.raises(openai.RateLimitError) as info:
        model.complete("s", [UserText("x")], [])
    assert slept == [] and infra_error_kind(info.value) == "quota"


def test_groq_503s_are_retried_then_an_outage() -> None:
    errors = [
        status_error(openai.InternalServerError, 503) for _ in range(SERVER_ERROR_RETRIES + 1)
    ]
    model, slept = groq(Completions(*errors))
    with pytest.raises(openai.InternalServerError) as info:
        model.complete("s", [UserText("x")], [])
    assert len(slept) == SERVER_ERROR_RETRIES
    assert infra_error_kind(info.value) == "unavailable"


def test_groq_is_an_explicit_free_tier_with_the_paid_price() -> None:
    price = price_for(GPT_OSS)
    assert price is not None and price.free_tier and price.label == "free tier"
    assert price.cost(TokenUsage(input_tokens=10**6, output_tokens=10**6)) == 0
    assert price.if_billed == Price(0.15, 0.075, 0.60)
    assert price_for("groq/llama-9-mega") is None  # not listed: unknown, never free
    settings = describe_model(GPT_OSS, "low")
    assert "api.groq.com" in settings["api"]
    assert settings["price_per_1m"] == (
        "free tier ($0); if billing is enabled: $0.15 in / $0.075 cached / $0.6 out "
        "(checked 2026-11-04)"
    )


def test_groq_keys_are_redacted() -> None:
    assert "gsk_" not in clean_error("bad key gsk_AbCdEf0123456789XyZ0123 rejected")


# --- Ollama ----------------------------------------------------------------------------------


def test_make_chat_model_uses_local_ollama_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OPENAI_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    model = make_chat_model(LOCAL)  # no reasoning effort needed
    assert isinstance(model, OpenAICompatChatModel)
    assert model.model_id == "qwen3:8b"
    assert str(model._client.base_url).rstrip("/") == "http://localhost:11434/v1"


def test_ollama_request_omits_effort_and_tool_choice_unless_given() -> None:
    rec = Completions(completion("ok"), completion("ok"))
    model, _ = ollama(rec)
    model.complete("s", [UserText("x")], TOOLS)
    assert "reasoning_effort" not in rec.calls[0] and "tool_choice" not in rec.calls[0]
    assert rec.calls[0]["tools"]
    model, _ = ollama(rec, effort="think-hard")  # model-defined: sent unchecked
    model.complete("s", [UserText("x")], TOOLS)
    assert rec.calls[1]["reasoning_effort"] == "think-hard"


def test_ollama_not_running_is_a_clear_config_error_at_once() -> None:
    rec = Completions(refused(), completion("never reached"))
    model, slept = ollama(rec)
    with pytest.raises(LLMConfigError, match="ollama is not running at http://localhost:11434"):
        model.complete("s", [UserText("x")], [])
    assert slept == [] and len(rec.calls) == 1  # not retried


def test_ollama_timeouts_stay_infra_errors() -> None:
    timeout = openai.APITimeoutError(request=httpx2.Request("POST", OLLAMA.base_url))
    model, slept = ollama(Completions(timeout, timeout, timeout))
    with pytest.raises(openai.APITimeoutError) as info:
        model.complete("s", [UserText("x")], [])
    assert len(slept) == 2 and infra_error_kind(info.value) == "timeout"


def test_ollama_missing_model_says_how_to_pull_it() -> None:
    model, _ = ollama(Completions(status_error(openai.NotFoundError, 404)))
    with pytest.raises(LLMConfigError, match="ollama pull qwen3:8b"):
        model.complete("s", [UserText("x")], [])


def test_ollama_is_priced_local() -> None:
    price = price_for(LOCAL)
    assert price is not None and price.local and not price.free_tier and price.label == "local"
    assert price.cost(TokenUsage(input_tokens=10**6, output_tokens=10**6)) == 0
    settings = describe_model(LOCAL)
    assert settings["price_per_1m"].startswith("local ($0")
    assert settings["reasoning_effort"] == "not sent (model default)"
    lines = describe(estimate([AgentSpec("tool_using", LOCAL)], BUNDLES[:1], k=1))
    assert "$0.00 (local)" in next(line for line in lines if LOCAL in line)


def test_an_experiment_stops_with_a_clear_message_when_ollama_is_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def down(spec: str, **kwargs: Any) -> Any:
        provider, model_id = split_spec(spec)
        return OpenAICompatChatModel(
            ENDPOINTS[provider],
            model_id,
            reasoning_effort=None,
            client=client(Completions(refused())),
        )

    monkeypatch.setattr(registry, "make_chat_model", down)
    db = tmp_path / "o.db"
    result = invoke(
        "experiment", "--agents", "tool_using", "--models", LOCAL, "--no-judge",
        "--scenarios", "easy-control", "--k", "2", "--workers", "1", "--max-cost", "0",
        "--db", f"sqlite:///{db}", "--reports", str(tmp_path),
    )  # fmt: skip
    assert result.exit_code == 2, result.output
    assert "stopped: ollama is not running" in result.flat and "ollama serve" in result.flat
    with Session(make_engine(f"sqlite:///{db}")) as session:
        assert [r for r in list_runs(session) if r.status == "infra_error"] == []


def test_local_run_is_labelled_in_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake(spec: str, **kwargs: Any) -> Any:
        submit = reply(ToolCall(name="submit_final", arguments=handoff()))
        return FakeChatModel([submit], split_spec(spec)[1])

    monkeypatch.setattr(registry, "make_chat_model", fake)
    result = invoke(
        "experiment", "--agents", "tool_using", "--models", f"{LOCAL},{GPT_OSS}",
        "--reasoning-effort", "low", "--no-judge", "--scenarios", "easy-control", "--k", "1",
        "--max-cost", "0", "--db", f"sqlite:///{tmp_path / 'r.db'}", "--reports", str(tmp_path),
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    report = (tmp_path / "experiment-1.md").read_text()
    assert "tool_using:qwen3:8b (local)" in report
    assert "tool_using:openai/gpt-oss-120b (free tier)" in report
    assert "$0.00 (local)" in report
    assert "Run locally: ollama/qwen3:8b" in report
    assert "Run on a free tier: groq/openai/gpt-oss-120b" in report
    assert "Google's terms" not in report


# --- Judge rule and circuit breaker apply to both ---------------------------------------------


@pytest.mark.parametrize("spec", [GPT_OSS, LOCAL])
def test_the_judge_must_differ_from_tested_groq_and_ollama_models(
    spec: str, tmp_path: Path
) -> None:
    result = invoke(
        "experiment", "--models", spec, "--reasoning-effort", "low", "--judge", spec,
        "--dry-run", "--db", f"sqlite:///{tmp_path / 'x.db'}",
    )  # fmt: skip
    assert result.exit_code == 2
    assert "the judge must be a different model" in result.flat


@pytest.mark.parametrize(
    ("spec", "error"),
    [
        (GPT_OSS, status_error(openai.InternalServerError, 503)),
        (LOCAL, status_error(openai.InternalServerError, 503)),
    ],
)
def test_the_breaker_trips_on_groq_and_ollama_outages(
    spec: str, error: Exception, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    done, breaker = _run_failing(spec, error, tmp_path, monkeypatch)
    assert breaker.tripped is not None and breaker.tripped.model == spec
    assert len(done) == 3
    assert all(d.outcome.status == "infra_error" for d in done)


def test_an_exhausted_groq_quota_stops_that_model_after_one_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = status_error(openai.RateLimitError, 429, **{"retry-after": "3600"})
    done, breaker = _run_failing(GPT_OSS, error, tmp_path, monkeypatch)
    assert breaker.tripped is None and list(breaker.exhausted) == [GPT_OSS]
    assert [(d.outcome.status, d.outcome.error_kind) for d in done] == [("infra_error", "quota")]


def _run_failing(
    spec: str, error: Exception, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[list[Any], CircuitBreaker]:
    def failing(model_spec: str, **kwargs: Any) -> Any:
        assert model_spec == spec
        provider, model_id = split_spec(model_spec)
        errors = [error] * (SERVER_ERROR_RETRIES + 1)
        return OpenAICompatChatModel(
            ENDPOINTS[provider],
            model_id,
            reasoning_effort=kwargs.get("reasoning_effort"),
            client=client(Completions(*errors)),
            sleep=lambda _: None,
        )

    monkeypatch.setattr(registry, "make_chat_model", failing)
    jobs = plan_jobs([AgentSpec("tool_using", spec, "low")], BUNDLES[:1], k=10)
    breaker = CircuitBreaker(threshold=3)
    with Session(make_engine(f"sqlite:///{tmp_path / 'b.db'}")) as session:
        done = run_jobs(session, jobs, workers=1, breaker=breaker)
    return done, breaker
