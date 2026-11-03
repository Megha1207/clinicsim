"""OpenAI Chat Completions adapter."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from clinicsim.core.trace import TokenUsage
from clinicsim.llm.base import (
    AssistantTurn,
    LLMConfigError,
    LLMResponse,
    LLMToolCall,
    Message,
    ToolResults,
    UserText,
)


def parse_arguments(raw: str) -> dict[str, Any]:
    """Decode tool arguments. Malformed JSON is passed through so the environment rejects it
    as an invalid call, rather than the run crashing."""
    try:
        value = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return {"_unparsed_arguments": raw}
    return value if isinstance(value, dict) else {"_unparsed_arguments": raw}


class OpenAIChatModel:
    provider = "openai"

    def __init__(
        self,
        model_id: str,
        *,
        max_tokens: int = 16000,
        seed: int | None = None,
        client: Any = None,
    ) -> None:
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.seed = seed
        if client is None:
            import openai

            try:
                client = openai.OpenAI()
            except openai.OpenAIError as exc:  # raised when OPENAI_API_KEY is unset
                raise LLMConfigError(f"OpenAI client could not be created: {exc}") from exc
        self._client = client

    def complete(
        self, system: str, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse:
        import openai

        wire: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for m in messages:
            wire += self._wire(m)
        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "messages": wire,
            "max_completion_tokens": self.max_tokens,
        }
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t["input_schema"],
                    },
                }
                for t in tools
            ]
        if self.seed is not None:
            kwargs["seed"] = self.seed
        try:
            response = self._client.chat.completions.create(**kwargs)
        except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
            raise LLMConfigError(f"OpenAI credentials rejected: {exc}") from exc
        except openai.NotFoundError as exc:
            raise LLMConfigError(f"Unknown OpenAI model {self.model_id!r}: {exc}") from exc

        choice = response.choices[0]
        msg = choice.message
        calls = tuple(
            LLMToolCall(
                id=tc.id, name=tc.function.name, arguments=parse_arguments(tc.function.arguments)
            )
            for tc in (msg.tool_calls or [])
            if tc.type == "function"
        )
        usage = response.usage
        return LLMResponse(
            text=(msg.content or "").strip() or None,
            tool_calls=calls,
            stop_reason=str(choice.finish_reason),
            usage=TokenUsage(
                input_tokens=usage.prompt_tokens if usage else 0,
                output_tokens=usage.completion_tokens if usage else 0,
            ),
            provider=self.provider,
        )

    @staticmethod
    def _wire(message: Message) -> list[dict[str, Any]]:
        if isinstance(message, UserText):
            return [{"role": "user", "content": message.text}]
        if isinstance(message, ToolResults):
            return [
                {"role": "tool", "tool_call_id": r.call_id, "content": r.content}
                for r in message.results
            ]
        assert isinstance(message, AssistantTurn)
        response = message.response
        out: dict[str, Any] = {"role": "assistant", "content": response.text}
        if response.tool_calls:
            out["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                }
                for c in response.tool_calls
            ]
        return [out]
