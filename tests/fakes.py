"""A scripted ChatModel so LLM agents can be tested without API keys."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from clinicsim.core.state import ToolCall
from clinicsim.core.trace import TokenUsage
from clinicsim.llm import LLMResponse, LLMToolCall, Message


def handoff(summary: str = "Done.", **extra: Any) -> dict[str, Any]:
    """Minimal valid submit_final arguments: the summary as one uncited plan claim."""
    return {"summary": summary, "claims": [{"text": summary, "field": "plan"}], **extra}


def reply(*calls: ToolCall, text: str | None = None, stop: str = "tool_use") -> LLMResponse:
    return LLMResponse(
        text=text,
        tool_calls=tuple(
            LLMToolCall(id=f"call-{id(c)}-{i}", name=c.name, arguments=c.arguments)
            for i, c in enumerate(calls)
        ),
        stop_reason=stop if calls else "end_turn",
        usage=TokenUsage(input_tokens=100, output_tokens=10),
    )


class FakeChatModel:
    """Returns the given responses in order, then plain text forever. Records every request."""

    provider = "fake"

    def __init__(self, responses: Sequence[LLMResponse], model_id: str = "fake-model") -> None:
        self.model_id = model_id
        self._responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def complete(
        self, system: str, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse:
        self.requests.append({"system": system, "messages": list(messages), "tools": list(tools)})
        if self._responses:
            return self._responses.pop(0)
        return LLMResponse(text="I have nothing more to do.")


def one_call_per_reply(calls: Sequence[ToolCall]) -> list[LLMResponse]:
    return [reply(c, text=f"Next: {c.name}.") for c in calls]
