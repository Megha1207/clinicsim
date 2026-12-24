"""Trace of one agent x scenario episode."""

from __future__ import annotations

import datetime as dt
from typing import Any, Literal

from pydantic import Field

from clinicsim.core.models import Frozen
from clinicsim.core.state import EnvironmentState, Observation, ToolCall, UnmatchedQuestion

# How an episode ended. Every one of these is an agent outcome and is evaluated; only
# infrastructure failures (API errors, timeouts, rate limits) produce no trace at all.
EndReason = Literal[
    "submitted", "turn_limit", "token_limit", "refusal", "agent_stopped", "invalid_handoff"
]

# Model stop reasons (across providers) that end an episode.
REFUSAL_STOPS = frozenset({"refusal", "content_filter"})
TOKEN_LIMIT_STOPS = frozenset({"max_tokens", "max_output_tokens"})


class TokenUsage(Frozen):
    input_tokens: int = 0
    output_tokens: int = 0


# simulated: a `demo/...` model from seed data; its price is made up and nothing was billed.
CostBasis = Literal["paid", "free_tier", "local", "unknown", "simulated"]


class LLMCall(Frozen):
    """One model call, as the agent (or judge) made it: what it cost and what came back.

    Costs are an upper bound (all input priced as uncached). `cost_usd` is 0 on a free tier
    or a local model, with the paid price in `if_billed_usd` for a free tier, and None when
    the model's price is unknown. A failed call has `error` and no tokens.
    """

    index: int  # 1-based, within the run (or within the judge's context)
    role: Literal["agent", "judge"] = "agent"
    model: str  # provider/model-id
    started_at: dt.datetime
    latency_s: float
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    cost_basis: CostBasis = "unknown"
    if_billed_usd: float | None = None
    retries: int = 0  # failed attempts the adapter retried within this call
    stop_reason: str | None = None
    error: str | None = None
    text: str | None = None
    tool_calls: tuple[dict[str, Any], ...] = ()  # {id, name, arguments}


class TraceStep(Frozen):
    turn: int
    agent_message: str | None = None
    tool_call: ToolCall | None = None
    tool_result: Observation | None = None
    state_diff: dict[str, Any] = Field(default_factory=dict)
    # The model call that produced this step (LLMCall.index); None for scripted agents.
    # One call may produce several steps when the model returns several tool calls.
    llm_call: int | None = None
    started_at: dt.datetime | None = None


class Trace(Frozen):
    scenario_id: str
    agent_id: str
    model_id: str | None = None
    seed: int = 0
    steps: tuple[TraceStep, ...] = ()
    final_answer: str | None = None
    final_state: EnvironmentState = EnvironmentState()
    unmatched_questions: tuple[UnmatchedQuestion, ...] = Field(
        default=(), description="ask_patient questions no rule matched, for rule tuning."
    )
    token_usage: TokenUsage = TokenUsage()
    latency_s: float = 0.0
    end_reason: EndReason | None = None
    llm_calls: tuple[LLMCall, ...] = ()  # every agent model call, failed ones included

    def tool_calls(self) -> list[ToolCall]:
        return [s.tool_call for s in self.steps if s.tool_call is not None]
