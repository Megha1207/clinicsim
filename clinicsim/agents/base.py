"""The interface every agent implements."""

from __future__ import annotations

import datetime as dt
from typing import Any, Protocol

from clinicsim.core.models import Demographics, Frozen, Scenario
from clinicsim.core.state import Observation, ToolCall
from clinicsim.core.trace import TokenUsage


class TaskBrief(Frozen):
    """What an agent is told at the start of an episode. Never includes expectations."""

    scenario_id: str
    goal: str
    role: str
    as_of: dt.date
    patient: Demographics
    brief_summary: str = ""

    @classmethod
    def from_scenario(cls, s: Scenario) -> TaskBrief:
        return cls(
            scenario_id=s.id,
            goal=s.goal,
            role=s.permissions.role,
            as_of=s.as_of,
            patient=s.patient,
            brief_summary=s.brief_summary,
        )


class AgentStep(Frozen):
    """One agent turn. `tool_call=None` means the agent has stopped."""

    message: str | None = None
    tool_call: ToolCall | None = None
    usage: TokenUsage = TokenUsage()
    stop_reason: str | None = None  # why the model stopped, when tool_call is None
    llm_call: int | None = None  # the model call this step came from (see LLMCall.index)


class Agent(Protocol):
    agent_id: str
    model_id: str | None

    def start(self, brief: TaskBrief, tools: list[dict[str, Any]]) -> None: ...

    def step(self, observation: Observation | None) -> AgentStep:
        """Receive the previous tool result (None on the first turn) and choose the next step."""
        ...
