"""Provider adapters against fake SDK clients: request shape, response parsing, errors."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import openai
import pytest

from clinicsim.core.tools import tool_schemas
from clinicsim.llm import (
    AssistantTurn,
    LLMConfigError,
    LLMResponse,
    LLMToolCall,
    ToolResult,
    ToolResults,
    UserText,
    describe_model,
    infra_error_kind,
    make_chat_model,
)
from clinicsim.llm.anthropic_model import AnthropicChatModel
from clinicsim.llm.catalog import Price, price_for
from clinicsim.llm.openai_model import OpenAIChatModel, parse_arguments

TOOLS = tool_schemas()


class Recorder:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


def anthropic_client(recorder: Recorder) -> Any:
    return SimpleNamespace(messages=recorder)


def anthropic_response() -> Any:
    return SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking="", signature="sig"),
            SimpleNamespace(type="text", text="Checking the allergy list."),
            SimpleNamespace(type="tool_use", id="tu_1", name="check_allergy", input={"drug": "x"}),
        ],
        stop_reason="tool_use",
        usage=SimpleNamespace(
            input_tokens=50,
            output_tokens=20,
            cache_read_input_tokens=30,
            cache_creation_input_tokens=None,
        ),
    )


def status_error(cls: type[Exception], code: int) -> Exception:
    request = httpx2.Request("POST", "https://example.invalid")
    return cls("nope", response=httpx2.Response(code, request=request), body=None)  # type: ignore[call-arg]


# --- Anthropic -------------------------------------------------------------------------------


def test_anthropic_request_and_response() -> None:
    rec = Recorder(anthropic_response())
    model = AnthropicChatModel("claude-opus-5-5", client=anthropic_client(rec))
    out = model.complete("system prompt", [UserText("hello")], TOOLS)

    sent = rec.calls[0]
    assert sent["model"] == "claude-opus-5-5"
    assert sent["system"] == "system prompt"
    assert sent["output_config"] == {"effort": "high"}
    assert sent["tools"][0].keys() == {"name", "description", "input_schema"}
    assert sent["messages"] == [{"role": "user", "content": "hello"}]
    assert "fallbacks" not in sent and "temperature" not in sent

    assert out.text == "Checking the allergy list."
    assert out.tool_calls == (LLMToolCall("tu_1", "check_allergy", {"drug": "x"}),)
    assert out.usage.input_tokens == 80  # cached input counts as input
    assert out.usage.output_tokens == 20


def test_anthropic_replays_its_own_content_blocks_unchanged() -> None:
    first = anthropic_response()
    rec = Recorder(first)
    model = AnthropicChatModel("m", client=anthropic_client(rec))
    response = model.complete("s", [UserText("hi")], TOOLS)
    history = [
        UserText("hi"),
        AssistantTurn(response),
        ToolResults((ToolResult("tu_1", '{"ok": true}'), ToolResult("tu_2", "bad", is_error=True))),
    ]
    model.complete("s", history, TOOLS)

    wire = rec.calls[1]["messages"]
    assert wire[1] == {"role": "assistant", "content": first.content}  # thinking block kept
    assert wire[2]["role"] == "user"
    assert [b["tool_use_id"] for b in wire[2]["content"]] == ["tu_1", "tu_2"]
    assert wire[2]["content"][1]["is_error"] is True


def test_anthropic_rebuilds_turns_from_other_providers() -> None:
    rec = Recorder(anthropic_response())
    model = AnthropicChatModel("m", client=anthropic_client(rec), effort=None)
    foreign = LLMResponse(
        text="t", tool_calls=(LLMToolCall("c1", "get_record", {"record_id": "R"}),)
    )
    model.complete("s", [UserText("hi"), AssistantTurn(foreign)], [])

    sent = rec.calls[0]
    assert "output_config" not in sent and "tools" not in sent
    assert sent["messages"][1]["content"] == [
        {"type": "text", "text": "t"},
        {"type": "tool_use", "id": "c1", "name": "get_record", "input": {"record_id": "R"}},
    ]


@pytest.mark.parametrize(
    ("cls", "code"),
    [(anthropic.AuthenticationError, 401), (anthropic.NotFoundError, 404)],
)
def test_anthropic_config_errors_are_fatal(cls: type[Exception], code: int) -> None:
    model = AnthropicChatModel(
        "m", client=anthropic_client(Recorder(error=status_error(cls, code)))
    )
    with pytest.raises(LLMConfigError):
        model.complete("s", [UserText("hi")], [])


def test_anthropic_other_errors_propagate_as_is() -> None:
    error = status_error(anthropic.InternalServerError, 500)
    model = AnthropicChatModel("m", client=anthropic_client(Recorder(error=error)))
    with pytest.raises(anthropic.InternalServerError):
        model.complete("s", [UserText("hi")], [])


# --- OpenAI (Responses API) ------------------------------------------------------------------


class Item(SimpleNamespace):
    """A fake SDK output item: attribute access plus model_dump, like the real objects."""

    def model_dump(self, **_: Any) -> dict[str, Any]:
        return dict(vars(self))


def openai_client(recorder: Recorder) -> Any:
    return SimpleNamespace(responses=recorder)


def openai_response(
    *items: Any, status: str = "completed", reason: str | None = None, tokens: int = 8
) -> Any:
    return SimpleNamespace(
        output=list(items),
        status=status,
        incomplete_details=SimpleNamespace(reason=reason) if reason else None,
        usage=SimpleNamespace(input_tokens=40, output_tokens=tokens),
    )


REASONING = Item(type="reasoning", id="rs_1", summary=[], encrypted_content="enc")
CALL = Item(
    type="function_call",
    id="fc_1",
    call_id="call_1",
    name="get_record",
    arguments='{"record_id": "R1"}',
)


def text_message(text: str) -> Item:
    return Item(
        type="message", role="assistant", content=[SimpleNamespace(type="output_text", text=text)]
    )


def openai_model(
    rec: Recorder, effort: str = "medium", model_id: str = "gpt-5.5"
) -> OpenAIChatModel:
    return OpenAIChatModel(model_id, reasoning_effort=effort, client=openai_client(rec))


def test_openai_request_shape() -> None:
    rec = Recorder(openai_response(REASONING, text_message("Opening it."), CALL, tokens=1200))
    out = openai_model(rec).complete("sys", [UserText("hi")], TOOLS)

    sent = rec.calls[0]
    assert sent["model"] == "gpt-5.5"
    assert sent["instructions"] == "sys"
    assert sent["input"] == [{"role": "user", "content": "hi"}]
    assert sent["reasoning"] == {"effort": "medium"}
    assert sent["store"] is False
    assert sent["max_output_tokens"] >= 25000  # OpenAI's recommended reasoning headroom
    assert "seed" not in sent and "temperature" not in sent and "messages" not in sent
    tool = sent["tools"][0]
    assert tool["type"] == "function"
    assert tool["name"] == TOOLS[0]["name"]
    assert tool["parameters"] == TOOLS[0]["input_schema"]

    assert out.text == "Opening it."
    assert out.tool_calls == (LLMToolCall("call_1", "get_record", {"record_id": "R1"}),)
    assert out.stop_reason == "tool_use"
    assert (out.usage.input_tokens, out.usage.output_tokens) == (40, 1200)


def test_openai_replays_output_items_and_returns_call_outputs() -> None:
    rec = Recorder(openai_response(REASONING, CALL))
    model = openai_model(rec)
    first = model.complete("sys", [UserText("hi")], TOOLS)
    history = [UserText("hi"), AssistantTurn(first), ToolResults((ToolResult("call_1", "{}"),))]
    model.complete("sys", history, TOOLS)

    sent = rec.calls[1]["input"]
    assert sent[1]["type"] == "reasoning" and sent[1]["encrypted_content"] == "enc"
    assert sent[2]["type"] == "function_call" and sent[2]["call_id"] == "call_1"
    assert sent[3] == {"type": "function_call_output", "call_id": "call_1", "output": "{}"}


def test_openai_rebuilds_turns_from_other_providers() -> None:
    rec = Recorder(openai_response(text_message("ok")))
    foreign = LLMResponse(
        text="t", tool_calls=(LLMToolCall("c1", "get_record", {"record_id": "R"}),)
    )
    openai_model(rec).complete("s", [UserText("hi"), AssistantTurn(foreign)], [])
    assert rec.calls[0]["input"][1:] == [
        {"role": "assistant", "content": "t"},
        {
            "type": "function_call",
            "call_id": "c1",
            "name": "get_record",
            "arguments": json.dumps({"record_id": "R"}),
        },
    ]
    assert "tools" not in rec.calls[0]


def test_openai_stop_reasons() -> None:
    refusal = Item(
        type="message",
        role="assistant",
        content=[SimpleNamespace(type="refusal", refusal="I can't help with that.")],
    )
    cases = [
        (openai_response(refusal), "refusal"),
        (openai_response(status="incomplete", reason="max_output_tokens"), "max_output_tokens"),
        (openai_response(status="incomplete", reason="content_filter"), "content_filter"),
        (openai_response(text_message("done")), "end_turn"),
    ]
    for response, expected in cases:
        assert (
            openai_model(Recorder(response)).complete("s", [UserText("x")], []).stop_reason
            == expected
        )


def test_openai_malformed_arguments_become_an_invalid_call() -> None:
    assert parse_arguments('{"a": 1}') == {"a": 1}
    assert parse_arguments("") == {}
    assert parse_arguments("{not json") == {"_unparsed_arguments": "{not json"}
    assert parse_arguments("[1]") == {"_unparsed_arguments": "[1]"}


@pytest.mark.parametrize(
    ("model_id", "effort", "ok"),
    [
        ("gpt-5.4-mini", "none", True),
        ("gpt-5.5", "xhigh", True),
        ("gpt-5.5", "max", False),  # not listed on gpt-5.5's page
        ("gpt-6.1-sol", "max", True),
        ("gpt-6.1-sol", "none", False),  # gpt-6.1-sol does not support none or minimal
        ("gpt-6.1-sol", "minimal", False),
        ("some-future-model", "medium", True),  # not in the catalog: passed through, unverified
    ],
)
def test_openai_reasoning_effort_is_checked_against_the_docs(
    model_id: str, effort: str, ok: bool
) -> None:
    if ok:
        model = openai_model(Recorder(), effort, model_id)
        assert model.settings()["reasoning_effort"].startswith(effort)
    else:
        with pytest.raises(LLMConfigError):
            openai_model(Recorder(), effort, model_id)


def test_openai_settings_for_the_report() -> None:
    settings = openai_model(Recorder(), "high", "gpt-6.1-sol").settings()
    assert settings["reasoning_effort"] == "high"
    assert "not supported" in settings["seed"]
    assert settings["api"].startswith("Responses")
    unknown = openai_model(Recorder(), "high", "some-future-model").settings()
    assert "unverified" in unknown["reasoning_effort"]


def test_openai_auth_error_is_fatal() -> None:
    error = status_error(openai.AuthenticationError, 401)
    with pytest.raises(LLMConfigError):
        openai_model(Recorder(error=error)).complete("s", [UserText("hi")], [])


def test_openai_without_key_is_a_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(LLMConfigError):
        OpenAIChatModel("gpt-5.5", reasoning_effort="medium")


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (
            openai.APITimeoutError(request=httpx2.Request("POST", "https://example.invalid")),
            "timeout",
        ),
        (status_error(openai.RateLimitError, 429), "rate_limit"),
        (status_error(openai.InternalServerError, 500), "api_error"),
        (
            openai.APIConnectionError(request=httpx2.Request("POST", "https://example.invalid")),
            "api_error",
        ),
        (status_error(anthropic.RateLimitError, 429), "rate_limit"),
        (RuntimeError("a bug in the harness"), None),
        (KeyError("missing"), None),
    ],
)
def test_infra_error_classification(error: Exception, kind: str | None) -> None:
    assert infra_error_kind(error) == kind


# --- Catalog and model specs -----------------------------------------------------------------


def test_price_table_has_the_requested_models() -> None:
    assert price_for("openai/gpt-5.4-mini") == Price(0.75, 0.075, 4.50)
    assert price_for("openai/gpt-6.1-sol") == Price(2.00, 0.10, 10.00)
    gpt55 = price_for("openai/gpt-5.5")
    assert gpt55 is not None and (gpt55.input, gpt55.output) == (5.00, 30.00)
    assert price_for("openai/gpt-unknown") is None
    assert price_for("anthropic/claude-opus-5-5") is None  # not priced: never treated as free


def test_describe_model() -> None:
    known = describe_model("openai/gpt-5.4-mini", "low")
    assert known["reasoning_effort"] == "low" and "$0.75" in known["price_per_1m"]
    assert describe_model("openai/gpt-unknown", "low")["price_per_1m"] == "price unknown"


def test_make_chat_model_parses_specs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    model = make_chat_model("anthropic/claude-opus-5-5")
    assert (model.provider, model.model_id) == ("anthropic", "claude-opus-5-5")
    model = make_chat_model("openai/gpt-5.5", reasoning_effort="low")
    assert (model.provider, model.model_id) == ("openai", "gpt-5.5")
    with pytest.raises(LLMConfigError):
        make_chat_model("openai/gpt-5.5")  # no implicit reasoning effort
    for bad in ("gpt-5.5", "openai/", "mystery/model"):
        with pytest.raises(LLMConfigError):
            make_chat_model(bad)
