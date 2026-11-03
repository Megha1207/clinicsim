"""Per-model facts used for cost estimates and request settings, with their sources.

Only values read from the providers' own pages go here. A model that is not listed has an
unknown price: it is never treated as free, and `--max-cost` refuses to run it.
"""

from __future__ import annotations

from dataclasses import dataclass

from clinicsim.core.trace import TokenUsage

CHECKED_ON = "2026-11-03"
OPENAI_PRICING_URL = "https://developers.openai.com/api/docs/pricing"


@dataclass(frozen=True)
class Price:
    """US dollars per 1M tokens, standard tier."""

    input: float
    cached_input: float
    output: float
    note: str = ""

    def cost(self, usage: TokenUsage) -> float:
        """Upper bound: every input token is priced as uncached."""
        return (usage.input_tokens * self.input + usage.output_tokens * self.output) / 1_000_000


@dataclass(frozen=True)
class ModelInfo:
    price: Price
    reasoning_efforts: tuple[str, ...]  # values the model's page lists
    default_effort: str
    source: str


OPENAI_MODELS: dict[str, ModelInfo] = {
    "gpt-5.4-mini": ModelInfo(
        price=Price(0.75, 0.075, 4.50),
        reasoning_efforts=("none", "low", "medium", "high", "xhigh"),
        default_effort="none",
        source="https://developers.openai.com/api/docs/models/gpt-5.4-mini",
    ),
    "gpt-5.5": ModelInfo(
        price=Price(5.00, 0.50, 30.00, note="prompts over 272K input tokens cost more"),
        reasoning_efforts=("none", "low", "medium", "high", "xhigh"),
        default_effort="medium",
        source="https://developers.openai.com/api/docs/models/gpt-5.5",
    ),
    "gpt-6.1-sol": ModelInfo(
        price=Price(2.00, 0.10, 10.00),
        reasoning_efforts=("low", "medium", "high", "xhigh", "max"),
        default_effort="medium",
        source="https://developers.openai.com/api/docs/models/gpt-6.1-sol",
    ),
}


def model_info(spec: str) -> ModelInfo | None:
    """Catalog entry for `provider/model-id`, or None if unknown."""
    provider, _, model_id = spec.partition("/")
    if provider == "openai":
        return OPENAI_MODELS.get(model_id)
    return None


def price_for(spec: str) -> Price | None:
    info = model_info(spec)
    return info.price if info else None
