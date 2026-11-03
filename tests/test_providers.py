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
    make_chat_model,
)
from clinicsim.llm.anthropic_model import AnthropicChatModel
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


# --- OpenAI ----------------------------------------------------------------------------------


def openai_client(recorder: Recorder) -> Any:
    return SimpleNamespace(chat=SimpleNamespace(completions=recorder))


def openai_response(arguments: str = '{"record_id": "R1"}') -> Any:
    call = SimpleNamespace(
        id="call_1",
        type="function",
        function=SimpleNamespace(name="get_record", arguments=arguments),
    )
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="Opening it.", tool_calls=[call]),
                finish_reason="tool_calls",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=40, completion_tokens=8),
    )


def test_openai_request_and_response() -> None:
    rec = Recorder(openai_response())
    model = OpenAIChatModel("m1", seed=7, client=openai_client(rec))
    first = model.complete("sys", [UserText("hi")], TOOLS)
    history = [UserText("hi"), AssistantTurn(first), ToolResults((ToolResult("call_1", "{}"),))]
    model.complete("sys", history, TOOLS)

    sent = rec.calls[1]
    assert sent["seed"] == 7
    assert sent["tools"][0]["type"] == "function"
    assert sent["tools"][0]["function"]["parameters"] == TOOLS[0]["input_schema"]
    wire = sent["messages"]
    assert wire[0] == {"role": "system", "content": "sys"}
    assert wire[2]["tool_calls"][0]["function"] == {
        "name": "get_record",
        "arguments": json.dumps({"record_id": "R1"}),
    }
    assert wire[3] == {"role": "tool", "tool_call_id": "call_1", "content": "{}"}

    assert first.tool_calls == (LLMToolCall("call_1", "get_record", {"record_id": "R1"}),)
    assert first.usage.input_tokens == 40 and first.usage.output_tokens == 8


def test_openai_malformed_arguments_become_an_invalid_call() -> None:
    assert parse_arguments('{"a": 1}') == {"a": 1}
    assert parse_arguments("") == {}
    assert parse_arguments("{not json") == {"_unparsed_arguments": "{not json"}
    assert parse_arguments("[1]") == {"_unparsed_arguments": "[1]"}


def test_openai_auth_error_is_fatal() -> None:
    error = status_error(openai.AuthenticationError, 401)
    model = OpenAIChatModel("m", client=openai_client(Recorder(error=error)))
    with pytest.raises(LLMConfigError):
        model.complete("s", [UserText("hi")], [])


def test_openai_without_key_is_a_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(LLMConfigError):
        OpenAIChatModel("m")


# --- Model specs -----------------------------------------------------------------------------


def test_make_chat_model_parses_specs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    model = make_chat_model("anthropic/claude-opus-5-5")
    assert (model.provider, model.model_id) == ("anthropic", "claude-opus-5-5")
    for bad in ("claude-opus-5-5", "anthropic/", "mystery/model"):
        with pytest.raises(LLMConfigError):
            make_chat_model(bad)
