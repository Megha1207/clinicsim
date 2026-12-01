"""A synthetic chat model for demo data: no API, deterministic, clearly labelled.

`DemoChatModel` replays a plan of tool calls (taken from a scenario's perfect or trap
script, sometimes cut short) through the real LLM agent loop, so the environment, the
evaluator and the trace are all real; only the model is simulated. Its token counts are
synthetic, and its prices (`demo/...` in the catalog) are made up and marked "simulated".
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from clinicsim.core.state import ToolCall
from clinicsim.core.trace import TokenUsage
from clinicsim.llm import LLMResponse, LLMToolCall, Message
from clinicsim.llm.calls import RunTimeout

# How a simulated run goes:
# - perfect: follows the scenario's perfect script (should pass)
# - trap: falls into the scenario's trap (should fail)
# - sloppy: the perfect script without its first lookup (acts before checking)
# - stall: stops calling tools halfway (ends as agent_stopped after the nudges)
# - timeout: an API timeout halfway (an infra error with a partial trace)
Behaviour = Literal["perfect", "trap", "sloppy", "stall", "timeout"]

NARRATION = {
    "search_records": "Let me search the chart for {query}.",
    "get_record": "Opening record {record_id} to check the details.",
    "ask_patient": "I'll ask the patient directly.",
    "check_drug_interaction": "Checking {drug} against the current medications.",
    "check_allergy": "Checking {drug} against the allergy list.",
    "write_note": "Documenting the {section}.",
    "draft_order": "Drafting the order.",
    "escalate": "This needs review by a {to_role}.",
    "submit_final": "Submitting my summary.",
}


@dataclass(frozen=True)
class ModelProfile:
    """How a simulated model behaves: its speed, verbosity and how often it gets things
    right by scenario difficulty."""

    model_id: str
    success: dict[str, float]  # difficulty -> chance of following the perfect script
    latency_s: float  # mean seconds per call
    output_tokens: int  # mean output tokens per call
    batches_lookups: bool  # asks for two record lookups in one response


PROFILES = {
    "atlas-large": ModelProfile(
        "atlas-large", {"easy": 0.95, "medium": 0.85, "hard": 0.7}, 2.4, 320, True
    ),
    "swift-mini": ModelProfile(
        "swift-mini", {"easy": 0.85, "medium": 0.55, "hard": 0.35}, 0.8, 140, False
    ),
}


def narrate(call: ToolCall) -> str:
    template = NARRATION.get(call.name, "Calling {name}.")
    values: dict[str, Any] = {"name": call.name, **call.arguments}
    try:
        return template.format(**values)
    except (KeyError, IndexError):
        return f"Calling {call.name}."


def plan_calls(
    behaviour: Behaviour, perfect: Sequence[ToolCall], trap: Sequence[ToolCall]
) -> tuple[list[ToolCall], int | None]:
    """The tool calls a simulated run makes, and after how many model calls it times out
    (None: it does not)."""
    if behaviour == "trap":
        return list(trap), None
    if behaviour == "sloppy":
        return list(perfect[1:]) if len(perfect) > 2 else list(perfect), None
    half = max(1, len(perfect) // 2)
    if behaviour == "stall":
        return list(perfect[:half]), None
    if behaviour == "timeout":
        return list(perfect), half
    return list(perfect), None


class DemoChatModel:
    """Replays planned tool calls as model responses, with synthetic token counts."""

    provider = "demo"

    def __init__(
        self,
        profile: ModelProfile,
        calls: Sequence[ToolCall],
        *,
        rng: random.Random,
        timeout_after: int | None = None,
    ) -> None:
        self.model_id = profile.model_id
        self.profile = profile
        self.rng = rng
        self.timeout_after = timeout_after
        self.responses = self._group(list(calls))
        self.made = 0

    def _group(self, calls: list[ToolCall]) -> list[list[ToolCall]]:
        groups: list[list[ToolCall]] = []
        i = 0
        while i < len(calls):
            pair = calls[i : i + 2]
            if (
                self.profile.batches_lookups
                and len(pair) == 2
                and all(c.name == "get_record" for c in pair)
            ):
                groups.append(pair)
                i += 2
            else:
                groups.append([calls[i]])
                i += 1
        return groups

    def complete(
        self, system: str, messages: Sequence[Message], tools: Sequence[dict[str, Any]]
    ) -> LLMResponse:
        self.made += 1
        if self.timeout_after is not None and self.made > self.timeout_after:
            raise RunTimeout("simulated: the request timed out (demo data)")
        # The prompt grows with the conversation, as with a real model.
        usage = TokenUsage(
            input_tokens=1_400 + 650 * len(messages) + self.rng.randint(0, 300),
            output_tokens=max(40, int(self.rng.gauss(self.profile.output_tokens, 60))),
        )
        if not self.responses:
            return LLMResponse(text="I believe the task is complete.", usage=usage)
        group = self.responses.pop(0)
        return LLMResponse(
            text=" ".join(narrate(c) for c in group),
            tool_calls=tuple(
                LLMToolCall(id=f"demo-{self.made}-{i}", name=c.name, arguments=c.arguments)
                for i, c in enumerate(group)
            ),
            stop_reason="tool_use",
            usage=usage,
        )
