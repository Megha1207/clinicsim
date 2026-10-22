"""Read-only helpers over a stored Trace. The evaluator never touches a live Environment."""

from __future__ import annotations

import json

from clinicsim.core.models import Scenario
from clinicsim.core.trace import Trace


def step_ref(trace: Trace, turn: int | None) -> int | None:
    """Index in `trace.steps` of the tool step at `turn`."""
    if turn is None:
        return None
    for i, step in enumerate(trace.steps):
        if step.tool_call is not None and step.turn == turn:
            return i
    return None


def step_refs(trace: Trace, turns: list[int]) -> tuple[int, ...]:
    refs = (step_ref(trace, t) for t in turns)
    return tuple(r for r in refs if r is not None)


def observed_text(scenario: Scenario, trace: Trace) -> str:
    """Everything the agent was shown: its brief, plus every successful tool result."""
    p = scenario.patient
    parts = [
        scenario.goal,
        scenario.brief_summary,
        f"{p.name} {p.dob.isoformat()} {p.sex} {p.mrn}",
    ]
    for step in trace.steps:
        result = step.tool_result
        if result is not None and result.ok:
            # Keep field order (name before dose) so values stay next to what they describe.
            parts.append(json.dumps(result.content))
    return "\n".join(parts)
