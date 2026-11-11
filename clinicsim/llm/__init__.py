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
from clinicsim.llm.errors import describe_error, infra_error_kind
from clinicsim.llm.pacing import RateLimitedChatModel, RateLimits

# Prefixes of model specs. Every endpoint of the `openai_compat` provider has its own prefix.
# Specs split on the first slash only: `groq/openai/gpt-oss-120b` is Groq's `openai/gpt-oss-120b`.
COMPAT_PREFIXES = ("gemini", "groq", "ollama")
PROVIDERS = ("anthropic", "openai", *COMPAT_PREFIXES)
# Providers whose models need an explicit reasoning effort (defaults differ by model). Ollama's
# efforts are model-defined, so for it the effort is optional.
EFFORT_PROVIDERS = ("openai", "gemini", "groq")


def make_chat_model(
    spec: str,
    *,
    reasoning_effort: str | None = None,
    limits: RateLimits | None = None,
    require_effort: bool = True,
) -> ChatModel:
    """Build a model from `provider/model-id`, e.g. `openai/gpt-5.5`, `gemini/gemini-3.8-flash`,
    `groq/openai/gpt-oss-120b` or `ollama/qwen3:8b`.

    There is no default model. SDKs are imported lazily. OpenAI, Gemini and Groq models need
    an explicit reasoning effort; for Ollama it is optional. With `limits`, every request (and,
    for the OpenAI-compatible adapter, every retry) waits for that model's requests-per-minute
    limiter.

    `require_effort=False` is only for `clinicsim ping`: with no effort given, none is sent and
    the provider's own default applies. Experiments always name one.
    """
    provider, sep, model_id = spec.partition("/")  # first slash only
    if not sep or not model_id:
        raise LLMConfigError(f"model must look like 'provider/model-id', got {spec!r}")
    limiter = limits.for_model(spec) if limits else None
    model: ChatModel
    if provider in COMPAT_PREFIXES:
        from clinicsim.llm.openai_compat_model import ENDPOINTS, OpenAICompatChatModel

        return OpenAICompatChatModel(  # checks the reasoning effort
            ENDPOINTS[provider],
            model_id,
            reasoning_effort=reasoning_effort,
            limiter=limiter,
            require_effort=require_effort,
        )
    if provider == "anthropic":
        from clinicsim.llm.anthropic_model import AnthropicChatModel

        model = AnthropicChatModel(model_id)
    elif provider == "openai":
        from clinicsim.llm.openai_model import OpenAIChatModel

        if not reasoning_effort and require_effort:
            raise LLMConfigError(f"{spec} needs an explicit reasoning effort")
        model = OpenAIChatModel(model_id, reasoning_effort=reasoning_effort)
    else:
        raise LLMConfigError(f"unknown provider {provider!r}; expected one of {PROVIDERS}")
    return RateLimitedChatModel(model, limiter) if limiter else model


def describe_model(spec: str, reasoning_effort: str | None = None) -> dict[str, str]:
    """Request settings and price for the report header, without building a client."""
    from clinicsim.llm.catalog import PRICES_CHECKED_ON, price_for

    provider, _, model_id = spec.partition("/")
    if provider in COMPAT_PREFIXES:
        from clinicsim.llm.openai_compat_model import ENDPOINTS
        from clinicsim.llm.openai_compat_model import describe as describe_compat

        settings = describe_compat(ENDPOINTS[provider], model_id, reasoning_effort)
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
    price = price_for(spec)
    if price is None:
        settings["price_per_1m"] = "price unknown"
    elif price.local:
        settings["price_per_1m"] = price.describe()
    else:
        settings["price_per_1m"] = f"{price.describe()} (checked {PRICES_CHECKED_ON[provider]})"
    return settings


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
    "describe_error",
    "describe_model",
    "infra_error_kind",
    "make_chat_model",
]
