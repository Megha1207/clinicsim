"""Per-model facts used for cost estimates and request settings, with their sources.

Only values read from the providers' own pages go here. A model that is not listed has an
unknown price: it is never treated as free, and `--max-cost` refuses to run it.

A free-tier entry is different: it is an explicit $0 price, taken from a pricing page that
lists the model as "Free of charge" on the free tier. It assumes the API key's project has no
billing enabled, so it also carries the paid price ("if billing is enabled").
"""

from __future__ import annotations

from dataclasses import dataclass

from clinicsim.core.trace import TokenUsage

CHECKED_ON = "2026-11-03"
OPENAI_PRICING_URL = "https://developers.openai.com/api/docs/pricing"
GEMINI_CHECKED_ON = "2026-11-04"
GEMINI_PRICING_URL = "https://aistudio.google.com/docs/pricing"
GEMINI_THINKING_URL = "https://aistudio.google.com/docs/thinking"


@dataclass(frozen=True)
class Price:
    """US dollars per 1M tokens, standard tier."""

    input: float
    cached_input: float | None  # None: not recorded
    output: float
    note: str = ""
    free_tier: bool = False
    if_billed: Price | None = None  # free-tier entries only: the paid price

    def cost(self, usage: TokenUsage) -> float:
        """Upper bound: every input token is priced as uncached."""
        return (usage.input_tokens * self.input + usage.output_tokens * self.output) / 1_000_000

    def rates(self) -> str:
        cached = f" / ${self.cached_input} cached" if self.cached_input is not None else ""
        note = f"; {self.note}" if self.note else ""
        return f"${self.input} in{cached} / ${self.output} out{note}"

    def describe(self) -> str:
        """Per 1M tokens, for the report header."""
        if not self.free_tier:
            return self.rates()
        billed = f"; if billing is enabled: {self.if_billed.rates()}" if self.if_billed else ""
        return f"free tier ($0){billed}"


def free_tier(if_billed: Price) -> Price:
    return Price(0.0, 0.0, 0.0, free_tier=True, if_billed=if_billed)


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


# Free tier only for the models the user runs; each is "Free of charge" on the free tier.
# Paid prices are the standard tier's; flash prices are introductory until 2026-12-31.
# Reasoning efforts are the thinking levels the thinking guide lists for each model, which the
# OpenAI-compatible endpoint maps `reasoning_effort` onto.
_FLASH_PAID_NOTE = "introductory until 2026-12-31; $1.50 in / $7.50 out from 2027-01-01"
GEMINI_MODELS: dict[str, ModelInfo] = {
    "gemini-3.8-flash": ModelInfo(
        price=free_tier(Price(0.75, None, 3.75, note=_FLASH_PAID_NOTE)),
        reasoning_efforts=("low", "medium", "high"),
        default_effort="medium",
        source=f"{GEMINI_PRICING_URL}; {GEMINI_THINKING_URL}",
    ),
    "gemini-3.6-flash": ModelInfo(
        price=free_tier(Price(0.75, None, 3.75, note=_FLASH_PAID_NOTE)),
        reasoning_efforts=("minimal", "low", "medium", "high"),
        default_effort="medium",
        source=f"{GEMINI_PRICING_URL}; {GEMINI_THINKING_URL}",
    ),
    "gemini-3.5-flash-lite": ModelInfo(
        price=free_tier(Price(0.30, None, 2.50)),
        reasoning_efforts=("minimal", "low", "medium", "high"),
        default_effort="minimal",
        source=f"{GEMINI_PRICING_URL}; {GEMINI_THINKING_URL}",
    ),
}

CATALOGS: dict[str, dict[str, ModelInfo]] = {"openai": OPENAI_MODELS, "gemini": GEMINI_MODELS}
PRICES_CHECKED_ON = {"openai": CHECKED_ON, "gemini": GEMINI_CHECKED_ON}


def model_info(spec: str) -> ModelInfo | None:
    """Catalog entry for `provider/model-id`, or None if unknown."""
    provider, _, model_id = spec.partition("/")
    return CATALOGS.get(provider, {}).get(model_id)


def price_for(spec: str) -> Price | None:
    info = model_info(spec)
    return info.price if info else None
