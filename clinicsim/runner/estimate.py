"""Pre-run token and cost estimates. Makes no API calls.

Each LLM agent is replayed on each scenario through its real prompt, tool list and history
handling, with a recording model that follows the scenario's perfect script. The size of every
request it would have sent is measured, then scaled:

- tokens are estimated as characters / 4 (no tokenizer is installed);
- real agents take more steps than the perfect script, so calls and input are multiplied by
  STEP_MARGIN;
- output, including reasoning tokens, is assumed to be OUTPUT_TOKENS_PER_CALL per call, since
  reasoning length cannot be measured before running.

These are planning numbers, not quotes. A missing price is reported as unknown, never as free.
A free-tier model is estimated at $0, with its paid price shown as the cost if billing is
enabled.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from clinicsim.agents.registry import LLM_AGENTS, AgentSpec
from clinicsim.core.state import ToolCall
from clinicsim.core.trace import TokenUsage
from clinicsim.eval.judge import JUDGE_PROMPT
from clinicsim.llm import AssistantTurn, LLMResponse, LLMToolCall, Message, ToolResults, UserText
from clinicsim.llm.catalog import Price, price_for
from clinicsim.runner.episode import run_episode
from clinicsim.scenarios.loader import ScenarioBundle

CHARS_PER_TOKEN = 4
STEP_MARGIN = 1.5
OUTPUT_TOKENS_PER_CALL = 2000
JUDGE_OUTPUT_TOKENS = 500


def _chars(system: str, messages: Sequence[Message], tools: Sequence[dict[str, Any]]) -> int:
    total = len(system) + len(json.dumps(list(tools)))
    for m in messages:
        if isinstance(m, UserText):
            total += len(m.text)
        elif isinstance(m, ToolResults):
            total += sum(len(r.content) for r in m.results)
        elif isinstance(m, AssistantTurn):
            total += len(m.response.text or "")
            total += sum(len(json.dumps(c.arguments)) + len(c.name) for c in m.response.tool_calls)
    return total


class _RecordingModel:
    """Follows a fixed list of tool calls and measures each request. Never calls an API."""

    provider = "estimate"

    def __init__(self, model_id: str, calls: Sequence[ToolCall]) -> None:
        self.model_id = model_id
        self._calls = list(calls)
        self.request_chars: list[int] = []

    def complete(
        self, system: str, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse:
        self.request_chars.append(_chars(system, messages, tools))
        if not self._calls:
            return LLMResponse(text="done")
        call = self._calls.pop(0)
        tool_call = LLMToolCall(f"est-{len(self.request_chars)}", call.name, call.arguments)
        return LLMResponse(text=None, tool_calls=(tool_call,), stop_reason="tool_use")


@dataclass
class ModelEstimate:
    model: str  # provider/model-id, with " (judge)" for the judge
    price: Price | None
    runs: int = 0
    calls: int = 0
    usage: TokenUsage = field(default_factory=TokenUsage)

    @property
    def cost(self) -> float | None:
        return self.price.cost(self.usage) if self.price else None

    @property
    def cost_if_billed(self) -> float | None:
        """The paid-tier cost of a free-tier model; otherwise the same as `cost`."""
        if self.price and self.price.free_tier:
            return self.price.if_billed.cost(self.usage) if self.price.if_billed else None
        return self.cost

    def add(self, calls: int, input_tokens: int, output_tokens: int, runs: int = 1) -> None:
        self.runs += runs
        self.calls += calls
        self.usage = TokenUsage(
            input_tokens=self.usage.input_tokens + input_tokens,
            output_tokens=self.usage.output_tokens + output_tokens,
        )


def _replay(kind: str, bundle: ScenarioBundle) -> tuple[int, int]:
    """(calls, input characters) for one run of an agent kind on a scenario."""
    calls = bundle.perfect.calls()
    if kind == "confident":  # it only ever submits a final answer
        calls = [c for c in calls if c.name == "submit_final"]
    model = _RecordingModel("estimate", calls)
    run_episode(LLM_AGENTS[kind](model), bundle.scenario)
    return len(model.request_chars), sum(model.request_chars)


def estimate(
    specs: Sequence[AgentSpec],
    bundles: Sequence[ScenarioBundle],
    k: int,
    *,
    judge_model: str | None = None,
    runs: Mapping[tuple[str, str], int] | None = None,
) -> list[ModelEstimate]:
    """One estimate per model used by the LLM agents, plus one for the judge if any.

    `runs` gives the number of runs per (agent label, scenario id) when it is not k for
    every pair, e.g. for the runs a resumed experiment still has to make.
    """
    by_model: dict[str, ModelEstimate] = {}
    replays = {
        (kind, b.scenario.id): _replay(kind, b)
        for kind in {s.kind for s in specs if s.is_llm}
        for b in bundles
    }
    llm_runs = 0
    for spec in specs:
        if not spec.is_llm:
            continue
        assert spec.model is not None
        est = by_model.setdefault(spec.model, ModelEstimate(spec.model, price_for(spec.model)))
        for b in bundles:
            n = k if runs is None else runs.get((spec.label, b.scenario.id), 0)
            calls, chars = replays[(spec.kind, b.scenario.id)]
            calls = round(calls * STEP_MARGIN)
            est.add(
                calls=calls * n,
                input_tokens=round(chars * STEP_MARGIN / CHARS_PER_TOKEN) * n,
                output_tokens=calls * OUTPUT_TOKENS_PER_CALL * n,
                runs=n,
            )
            llm_runs += n
    estimates = list(by_model.values())
    if judge_model and llm_runs:
        judge = ModelEstimate(f"{judge_model} (judge)", price_for(judge_model))
        per_call = round((len(JUDGE_PROMPT) + 4000) / CHARS_PER_TOKEN)  # prompt + task + answer
        judge.add(
            calls=llm_runs,
            input_tokens=per_call * llm_runs,
            output_tokens=JUDGE_OUTPUT_TOKENS * llm_runs,
            runs=0,
        )
        estimates.append(judge)
    return estimates


def total_cost(estimates: Sequence[ModelEstimate]) -> float | None:
    """None if any price is unknown: an unknown price is never counted as zero."""
    costs = [e.cost for e in estimates]
    return None if any(c is None for c in costs) else sum(c for c in costs if c is not None)


def total_cost_if_billed(estimates: Sequence[ModelEstimate]) -> float | None:
    costs = [e.cost_if_billed for e in estimates]
    return None if any(c is None for c in costs) else sum(c for c in costs if c is not None)


def _money(value: float | None) -> str:
    return f"${value:,.2f}" if value is not None else "price unknown"


def describe(estimates: Sequence[ModelEstimate]) -> list[str]:
    lines = []
    for e in estimates:
        cost = _money(e.cost)
        if e.price and e.price.free_tier:
            cost += f" (free tier; if billing is enabled: {_money(e.cost_if_billed)})"
        elif e.price and e.price.local:
            cost += " (local)"
        lines.append(
            f"  {e.model:<34} {e.calls:>6,} calls  {e.usage.input_tokens:>12,} in  "
            f"{e.usage.output_tokens:>11,} out  {cost}"
        )
    total = total_cost(estimates)
    shown = _money(total)
    if any(e.price and e.price.free_tier for e in estimates):
        shown += f" (if billing is enabled: {_money(total_cost_if_billed(estimates))})"
    lines.append(f"  Estimated total: {shown} (upper bound: cache discounts ignored)")
    lines.append(
        f"  Assumptions: chars/{CHARS_PER_TOKEN} per token, {STEP_MARGIN}x the perfect script's "
        f"steps, {OUTPUT_TOKENS_PER_CALL:,} output tokens (incl. reasoning) per call."
    )
    return lines
