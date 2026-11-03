"""Provider-neutral LLM interface and the Anthropic, OpenAI and OpenAI-compatible adapters."""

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
from clinicsim.llm.pacing import RateLimitedChatModel, RateLimits

# Prefixes of model specs. Every endpoint of the `openai_compat` provider has its own prefix.
COMPAT_PREFIXES = ("gemini",)
PROVIDERS = ("anthropic", "openai", *COMPAT_PREFIXES)
# Providers whose models need an explicit reasoning effort (defaults differ by model).
EFFORT_PROVIDERS = ("openai", *COMPAT_PREFIXES)


def make_chat_model(
    spec: str, *, reasoning_effort: str | None = None, limits: RateLimits | None = None
) -> ChatModel:
    """Build a model from `provider/model-id`, e.g. `openai/gpt-5.5` or `gemini/gemini-3.8-flash`.

    There is no default model. SDKs are imported lazily. OpenAI and OpenAI-compatible models
    need an explicit reasoning effort. With `limits`, every request (and, for the
    OpenAI-compatible adapter, every retry) waits for that model's requests-per-minute limiter.
    """
    provider, sep, model_id = spec.partition("/")
    if not sep or not model_id:
        raise LLMConfigError(f"model must look like 'provider/model-id', got {spec!r}")
    limiter = limits.for_model(spec) if limits else None
    model: ChatModel
    if provider in COMPAT_PREFIXES:
        from clinicsim.llm.openai_compat_model import ENDPOINTS, OpenAICompatChatModel

        if not reasoning_effort:
            raise LLMConfigError(f"{spec} needs an explicit reasoning effort")
        return OpenAICompatChatModel(
            ENDPOINTS[provider], model_id, reasoning_effort=reasoning_effort, limiter=limiter
        )
    if provider == "anthropic":
        from clinicsim.llm.anthropic_model import AnthropicChatModel

        model = AnthropicChatModel(model_id)
    elif provider == "openai":
        from clinicsim.llm.openai_model import OpenAIChatModel

        if not reasoning_effort:
            raise LLMConfigError(f"{spec} needs an explicit reasoning effort")
        model = OpenAIChatModel(model_id, reasoning_effort=reasoning_effort)
    else:
        raise LLMConfigError(f"unknown provider {provider!r}; expected one of {PROVIDERS}")
    return RateLimitedChatModel(model, limiter) if limiter else model


def describe_model(spec: str, reasoning_effort: str | None = None) -> dict[str, str]:
    """Request settings and price for the report header, without building a client."""
    from clinicsim.llm.catalog import PRICES_CHECKED_ON, model_info

    provider, _, model_id = spec.partition("/")
    if provider in COMPAT_PREFIXES:
        from clinicsim.llm.openai_compat_model import ENDPOINTS
        from clinicsim.llm.openai_compat_model import describe as describe_compat

        settings = describe_compat(ENDPOINTS[provider], model_id, reasoning_effort or "unset")
    elif provider == "openai":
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
        f"{info.price.describe()} (checked {PRICES_CHECKED_ON[provider]})"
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
    "EFFORT_PROVIDERS",
    "PROVIDERS",
    "AssistantTurn",
    "ChatModel",
    "LLMConfigError",
    "LLMResponse",
    "LLMToolCall",
    "Message",
    "RateLimits",
    "ToolResult",
    "ToolResults",
    "UserText",
    "describe_model",
    "infra_error_kind",
    "make_chat_model",
]
