"""OpenAI Responses API adapter.

The Responses API is used rather than Chat Completions because some models (e.g.
gpt-6.1-sol) support tool calling only there. Requests are stateless (`store=False`), and
each response's output items, including encrypted reasoning items, are replayed unchanged,
as OpenAI's reasoning guide requires for manual tool loops.
"""

from __future__ import annotations

import json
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
from clinicsim.llm.catalog import OPENAI_MODELS

# OpenAI's reasoning guide recommends reserving at least 25,000 tokens for reasoning and output.
DEFAULT_MAX_OUTPUT_TOKENS = 32000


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
        reasoning_effort: str | None,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        client: Any = None,
    ) -> None:
        info = OPENAI_MODELS.get(model_id)
        if info and reasoning_effort and reasoning_effort not in info.reasoning_efforts:
            raise LLMConfigError(
                f"{model_id} does not support reasoning effort {reasoning_effort!r}; "
                f"its documented values are {', '.join(info.reasoning_efforts)}"
            )
        self.model_id = model_id
        self.reasoning_effort = reasoning_effort
        self.max_output_tokens = max_output_tokens
        if client is None:
            import openai

            try:
                client = openai.OpenAI(
                    timeout=llm_calls.http_timeout(llm_calls.REQUEST_TIMEOUT_SECONDS)
                )
            except openai.OpenAIError as exc:  # raised when OPENAI_API_KEY is unset
                raise LLMConfigError(f"OpenAI client could not be created: {exc}") from exc
        self._client = client

    def settings(self) -> dict[str, str]:
        return describe(self.model_id, self.reasoning_effort, self.max_output_tokens)

    def complete(
        self, system: str, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse:
        import openai

        items: list[Any] = []
        for m in messages:
            items += self._wire(m)
        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "instructions": system,
            "input": items,
            "max_output_tokens": self.max_output_tokens,
            "store": False,
        }
        if self.reasoning_effort:  # always set, except by `clinicsim ping` without an effort
            kwargs["reasoning"] = {"effort": self.reasoning_effort}
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t["input_schema"],
                    "strict": False,  # strict mode would require every property be required
                }
                for t in tools
            ]
        try:
            response = self._client.responses.create(**kwargs, timeout=llm_calls.http_timeout())
        except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
            raise LLMConfigError(f"OpenAI credentials rejected: {exc}") from exc
        except openai.NotFoundError as exc:
            raise LLMConfigError(f"Unknown OpenAI model {self.model_id!r}: {exc}") from exc

        texts: list[str] = []
        calls: list[LLMToolCall] = []
        refused = False
        for item in response.output:
            if item.type == "function_call":
                calls.append(LLMToolCall(item.call_id, item.name, parse_arguments(item.arguments)))
            elif item.type == "message":
                for part in item.content:
                    if part.type == "output_text":
                        texts.append(part.text)
                    elif part.type == "refusal":
                        refused = True
                        texts.append(part.refusal)
        usage = response.usage
        return LLMResponse(
            text="".join(texts).strip() or None,
            tool_calls=tuple(calls),
            stop_reason=_stop_reason(response, refused, bool(calls)),
            usage=TokenUsage(
                input_tokens=usage.input_tokens if usage else 0,
                output_tokens=usage.output_tokens if usage else 0,  # includes reasoning tokens
            ),
            raw=[item.model_dump(mode="json", exclude_none=True) for item in response.output],
            provider=self.provider,
        )

    def _wire(self, message: Message) -> list[dict[str, Any]]:
        if isinstance(message, UserText):
            return [{"role": "user", "content": message.text}]
        if isinstance(message, ToolResults):
            return [
                {"type": "function_call_output", "call_id": r.call_id, "output": r.content}
                for r in message.results
            ]
        assert isinstance(message, AssistantTurn)
        response = message.response
        if response.provider == self.provider and response.raw is not None:
            return list(response.raw)  # reasoning, message and function_call items, unchanged
        out: list[dict[str, Any]] = []
        if response.text:
            out.append({"role": "assistant", "content": response.text})
        out += [
            {
                "type": "function_call",
                "call_id": c.id,
                "name": c.name,
                "arguments": json.dumps(c.arguments),
            }
            for c in response.tool_calls
        ]
        return out


def describe(
    model_id: str, reasoning_effort: str | None, max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
) -> dict[str, str]:
    """The request settings, for the report header. Needs no client or key."""
    verified = model_id in OPENAI_MODELS
    return {
        "api": "Responses (store=false)",
        "reasoning_effort": (reasoning_effort or "not sent (model default)")
        + ("" if verified else " (model not in catalog; unverified)"),
        "seed": "not supported (the Responses API has no seed parameter)",
        "max_output_tokens": str(max_output_tokens),
    }


def _stop_reason(response: Any, refused: bool, has_calls: bool) -> str:
    if refused:
        return "refusal"
    if response.status == "incomplete":
        details = response.incomplete_details
        return str(details.reason) if details and details.reason else "incomplete"
    return "tool_use" if has_calls else "end_turn"
