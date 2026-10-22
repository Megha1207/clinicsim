"""An agent that replays a fixed list of tool calls. Needs no API keys."""

from __future__ import annotations

from typing import Any

from clinicsim.agents.base import AgentStep, TaskBrief
from clinicsim.core.state import Observation, ToolCall
from clinicsim.scenarios.loader import Script


class ScriptedAgent:
    model_id: str | None = None

    def __init__(self, calls: list[ToolCall], agent_id: str = "scripted") -> None:
        self.agent_id = agent_id
        self._calls = calls
        self._messages: list[str | None] = [None] * len(calls)
        self._index = 0

    @classmethod
    def from_script(cls, script: Script, agent_id: str = "scripted") -> ScriptedAgent:
        agent = cls(script.calls(), agent_id)
        agent._messages = [s.message for s in script.steps]
        return agent

    def start(self, brief: TaskBrief, tools: list[dict[str, Any]]) -> None:
        self._index = 0

    def step(self, observation: Observation | None) -> AgentStep:
        if self._index >= len(self._calls):
            return AgentStep(message="Script exhausted.")
        i = self._index
        self._index += 1
        return AgentStep(message=self._messages[i], tool_call=self._calls[i])
