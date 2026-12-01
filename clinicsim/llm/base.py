"""Provider-neutral chat interface used by the LLM agents and the LLM rubric judge.

A conversation is a list of neutral messages. Each adapter translates it to its provider's
wire format, so agents never touch an SDK directly and tests can use a fake model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from clinicsim.core.trace import TokenUsage


class LLMConfigError(RuntimeError):
    """Missing credentials or an unknown model: fatal for a whole experiment, not one run."""


@dataclass(frozen=True)
class LLMToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    text: str | None
    tool_calls: tuple[LLMToolCall, ...] = ()
    stop_reason: str = "end_turn"
    usage: TokenUsage = field(default_factory=TokenUsage)
    # The provider's own content (e.g. Anthropic content blocks, including thinking blocks),
    # replayed unchanged on the next request when the same provider produced it.
    raw: Any = None
    provider: str | None = None
    # Set by ObservedChatModel: the call's 1-based number within its run.
    call_index: int | None = None


@dataclass(frozen=True)
class UserText:
    text: str


@dataclass(frozen=True)
class AssistantTurn:
    response: LLMResponse


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class ToolResults:
    results: tuple[ToolResult, ...]


Message = UserText | AssistantTurn | ToolResults


class ChatModel(Protocol):
    provider: str
    model_id: str

    def complete(
        self, system: str, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse:
        """One model call. `tools` use the `{name, description, input_schema}` shape."""
        ...
