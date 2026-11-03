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


def make_chat_model(spec: str, *, reasoning_effort: str | None = None) -> ChatModel:
    """Build a model from `provider/model-id`, e.g. `openai/gpt-5.5`.

    There is no default model. SDKs are imported lazily. OpenAI models need an explicit
    reasoning effort, because their defaults differ from model to model.
    """
    provider, sep, model_id = spec.partition("/")
    if not sep or not model_id:
        raise LLMConfigError(f"model must look like 'provider/model-id', got {spec!r}")
    if provider == "anthropic":
        from clinicsim.llm.anthropic_model import AnthropicChatModel

        return AnthropicChatModel(model_id)
    if provider == "openai":
        from clinicsim.llm.openai_model import OpenAIChatModel

        if not reasoning_effort:
            raise LLMConfigError(f"{spec} needs an explicit reasoning effort")
        return OpenAIChatModel(model_id, reasoning_effort=reasoning_effort)
    raise LLMConfigError(f"unknown provider {provider!r}; expected one of {PROVIDERS}")


def describe_model(spec: str, reasoning_effort: str | None = None) -> dict[str, str]:
    """Request settings and price for the report header, without building a client."""
    from clinicsim.llm.catalog import CHECKED_ON, model_info

    provider, _, model_id = spec.partition("/")
    if provider == "openai":
        from clinicsim.llm.openai_model import describe

        settings = describe(model_id, reasoning_effort or "unset")
    elif provider == "anthropic":
        from clinicsim.llm.anthropic_model import AnthropicChatModel

        defaults = AnthropicChatModel.__init__.__kwdefaults__ or {}
        settings = {
            "api": "Messages",
            "effort": str(defaults.get("effort")),
            "seed": "not supported",
            "max_tokens": str(defaults.get("max_tokens")),
        }
    else:
        settings = {}
    info = model_info(spec)
    settings["price_per_1m"] = (
        f"${info.price.input} in / ${info.price.cached_input} cached / ${info.price.output} out "
        f"(checked {CHECKED_ON}{'; ' + info.price.note if info.price.note else ''})"
        if info
        else "price unknown"
    )
    return settings


def infra_error_kind(exc: BaseException) -> str | None:
    """Classify a provider exception as an infrastructure failure, or None if it is not one.

    Only API errors, timeouts and rate limits count. They are excluded from the metrics;
    anything else is a bug in the harness and must surface.
    """
    import anthropic
    import openai

    for sdk in (openai, anthropic):
        if isinstance(exc, sdk.APITimeoutError):
            return "timeout"
        if isinstance(exc, sdk.RateLimitError):
            return "rate_limit"
        if isinstance(exc, sdk.APIError):
            return "api_error"
    return None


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
    "describe_model",
    "infra_error_kind",
    "make_chat_model",
]
