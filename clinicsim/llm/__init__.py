"""Provider-neutral LLM interface and the Anthropic and OpenAI adapters."""

from __future__ import annotations

from clinicsim.llm.base import (
    AssistantTurn,
    ChatModel,
    LLMConfigError,
    LLMResponse,
    LLMToolCall,
    Message,
    ToolResult,
    ToolResults,
    UserText,
)

PROVIDERS = ("anthropic", "openai")


def make_chat_model(spec: str, *, seed: int | None = None) -> ChatModel:
    """Build a model from `provider/model-id`, e.g. `anthropic/claude-opus-5-5`.

    SDKs are imported lazily, so nothing here needs an API key until a call is made.
    """
    provider, sep, model_id = spec.partition("/")
    if not sep or not model_id:
        raise LLMConfigError(f"model must look like 'provider/model-id', got {spec!r}")
    if provider == "anthropic":
        from clinicsim.llm.anthropic_model import AnthropicChatModel

        return AnthropicChatModel(model_id)
    if provider == "openai":
        from clinicsim.llm.openai_model import OpenAIChatModel

        return OpenAIChatModel(model_id, seed=seed)
    raise LLMConfigError(f"unknown provider {provider!r}; expected one of {PROVIDERS}")


__all__ = [
    "PROVIDERS",
    "AssistantTurn",
    "ChatModel",
    "LLMConfigError",
    "LLMResponse",
    "LLMToolCall",
    "Message",
    "ToolResult",
    "ToolResults",
    "UserText",
    "make_chat_model",
]
