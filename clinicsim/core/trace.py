"""Trace of one agent x scenario episode."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from clinicsim.core.models import Frozen
from clinicsim.core.state import EnvironmentState, Observation, ToolCall, UnmatchedQuestion

# How an episode ended. Every one of these is an agent outcome and is evaluated; only
# infrastructure failures (API errors, timeouts, rate limits) produce no trace at all.
EndReason = Literal["submitted", "turn_limit", "token_limit", "refusal", "agent_stopped"]

# Model stop reasons (across providers) that end an episode.
REFUSAL_STOPS = frozenset({"refusal", "content_filter"})
TOKEN_LIMIT_STOPS = frozenset({"max_tokens", "max_output_tokens"})


class TokenUsage(Frozen):
    input_tokens: int = 0
    output_tokens: int = 0


class TraceStep(Frozen):
    turn: int
    agent_message: str | None = None
    tool_call: ToolCall | None = None
    tool_result: Observation | None = None
    state_diff: dict[str, Any] = Field(default_factory=dict)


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

    def tool_calls(self) -> list[ToolCall]:
        return [s.tool_call for s in self.steps if s.tool_call is not None]
