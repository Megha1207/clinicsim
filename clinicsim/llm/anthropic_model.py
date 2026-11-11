"""Anthropic Messages API adapter."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from clinicsim.core.trace import TokenUsage
from clinicsim.llm import calls as llm_calls
from clinicsim.llm.base import (
    AssistantTurn,
    LLMConfigError,
    LLMResponse,
    LLMToolCall,
    Message,
    ToolResults,
    UserText,
)


class AnthropicChatModel:
    """Calls `messages.create` with client-side tools.

    Server-side refusal fallbacks are deliberately not enabled: a benchmark must measure the
    model it names, so a refusal is recorded as the agent stopping, not silently rerouted.
    """

    provider = "anthropic"

    def __init__(
        self,
        model_id: str,
        *,
        effort: str | None = "high",
        max_tokens: int = 16000,
        client: Any = None,
    ) -> None:
        self.model_id = model_id
        self.effort = effort
        self.max_tokens = max_tokens
        if client is None:
            import anthropic

            client = anthropic.Anthropic(
                timeout=llm_calls.http_timeout(llm_calls.REQUEST_TIMEOUT_SECONDS)
            )
        self._client = client

    def complete(
        self, system: str, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse:
        import anthropic

        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": [self._wire(m) for m in messages],
        }
        if tools:
            kwargs["tools"] = list(tools)
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        try:
            response = self._client.messages.create(**kwargs, timeout=llm_calls.http_timeout())
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
            raise LLMConfigError(f"Anthropic credentials rejected: {exc}") from exc
        except anthropic.NotFoundError as exc:
            raise LLMConfigError(f"Unknown Anthropic model {self.model_id!r}: {exc}") from exc

        text = "".join(b.text for b in response.content if b.type == "text").strip()
        calls = tuple(
            LLMToolCall(id=b.id, name=b.name, arguments=dict(b.input))
            for b in response.content
            if b.type == "tool_use"
        )
        u = response.usage
        return LLMResponse(
            text=text or None,
            tool_calls=calls,
            stop_reason=str(response.stop_reason),
            usage=TokenUsage(
                input_tokens=u.input_tokens
                + (u.cache_read_input_tokens or 0)
                + (u.cache_creation_input_tokens or 0),
                output_tokens=u.output_tokens,
            ),
            raw=response.content,
            provider=self.provider,
        )

    def _wire(self, message: Message) -> dict[str, Any]:
        if isinstance(message, UserText):
            return {"role": "user", "content": message.text}
        if isinstance(message, ToolResults):
            return {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": r.call_id,
                        "content": r.content,
                        "is_error": r.is_error,
                    }
                    for r in message.results
                ],
            }
        assert isinstance(message, AssistantTurn)
        response = message.response
        if response.provider == self.provider and response.raw is not None:
            # Replay content blocks unchanged, thinking blocks included.
            return {"role": "assistant", "content": response.raw}
        blocks: list[dict[str, Any]] = []
        if response.text:
            blocks.append({"type": "text", "text": response.text})
        blocks += [
            {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
            for c in response.tool_calls
        ]
        return {"role": "assistant", "content": blocks}
