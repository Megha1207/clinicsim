"""A tool-calling loop over any ChatModel, adapted to the one-call-per-step Agent interface.

A model may return several tool calls in one response. They are handed to the environment
one per step, and their results go back to the model together in a single message.
"""

from __future__ import annotations

import json
from collections import deque
from typing import Any

from clinicsim.agents.base import AgentStep, TaskBrief
from clinicsim.core.state import Observation, ToolCall
from clinicsim.core.trace import REFUSAL_STOPS, TOKEN_LIMIT_STOPS, TokenUsage
from clinicsim.llm import (
    AssistantTurn,
    ChatModel,
    LLMToolCall,
    Message,
    ToolResult,
    ToolResults,
    UserText,
)

NUDGE = (
    "You have not called a tool. Continue the task using the tools, and call submit_final "
    "with your handoff (summary and cited claims) when you are done."
)

# Stop reasons that end the episode as an agent outcome; re-prompting would change it.
TERMINAL_STOPS = REFUSAL_STOPS | TOKEN_LIMIT_STOPS


def render_brief(brief: TaskBrief, *, include_summary: bool = True) -> str:
    p = brief.patient
    lines = [
        f"Today's date: {brief.as_of.isoformat()}",
        f"Your role: {brief.role}",
        f"Patient: {p.name}, DOB {p.dob.isoformat()}, sex {p.sex}, MRN {p.mrn}",
        "",
        f"Task: {brief.goal.strip()}",
    ]
    if include_summary and brief.brief_summary:
        lines += ["", f"Triage summary: {brief.brief_summary.strip()}"]
    return "\n".join(lines)


def render_observation(observation: Observation) -> str:
    payload: dict[str, Any] = {"ok": observation.ok}
    if observation.ok:
        payload["result"] = observation.content
    else:
        payload["error"] = observation.error
    if observation.done:
        payload["episode_ended"] = True
    return json.dumps(payload, default=str)


class LLMAgent:
    def __init__(
        self,
        model: ChatModel,
        *,
        agent_id: str,
        system_prompt: str,
        tool_names: frozenset[str] | None = None,
        include_summary: bool = True,
        max_nudges: int = 2,
    ) -> None:
        self.model = model
        self.agent_id = agent_id
        self.model_id: str | None = model.model_id
        self.system_prompt = system_prompt
        self.tool_names = tool_names
        self.include_summary = include_summary
        self.max_nudges = max_nudges
        self._reset()

    def _reset(self) -> None:
        self._tools: list[dict[str, Any]] = []
        self._messages: list[Message] = []
        # Tool calls still to hand to the environment, with the model call they came from.
        self._queue: deque[tuple[LLMToolCall, int | None]] = deque()
        self._inflight: LLMToolCall | None = None
        self._results: list[ToolResult] = []
        self._nudges = 0

    def start(self, brief: TaskBrief, tools: list[dict[str, Any]]) -> None:
        self._reset()
        self._tools = [t for t in tools if self.tool_names is None or t["name"] in self.tool_names]
        self._messages.append(UserText(render_brief(brief, include_summary=self.include_summary)))

    def step(self, observation: Observation | None) -> AgentStep:
        if self._inflight is not None and observation is not None:
            self._results.append(
                ToolResult(
                    call_id=self._inflight.id,
                    content=render_observation(observation),
                    is_error=not observation.ok,
                )
            )
            self._inflight = None

        message: str | None = None
        usage = TokenUsage()
        call_index: int | None = None
        if not self._queue:
            if self._results:
                self._messages.append(ToolResults(tuple(self._results)))
                self._results = []
            while True:
                response = self.model.complete(self.system_prompt, self._messages, self._tools)
                self._messages.append(AssistantTurn(response))
                usage = TokenUsage(
                    input_tokens=usage.input_tokens + response.usage.input_tokens,
                    output_tokens=usage.output_tokens + response.usage.output_tokens,
                )
                message = response.text
                call_index = response.call_index
                if response.tool_calls:
                    self._queue.extend((call, call_index) for call in response.tool_calls)
                    break
                if response.stop_reason in TERMINAL_STOPS or self._nudges >= self.max_nudges:
                    return AgentStep(
                        message=message,
                        usage=usage,
                        stop_reason=response.stop_reason,
                        llm_call=call_index,
                    )
                self._nudges += 1
                self._messages.append(UserText(NUDGE))

        call, call_index = self._queue.popleft()
        self._inflight = call
        return AgentStep(
            message=message,
            tool_call=ToolCall(name=call.name, arguments=call.arguments, call_id=call.id),
            usage=usage,
            llm_call=call_index,
        )
