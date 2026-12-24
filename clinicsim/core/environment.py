"""The state machine: one pure `transition` function and a thin stateful `Environment` shell.

Every call, valid or not, is logged in `actions_taken` and advances the turn counter.
Unauthorized or malformed calls become error observations plus a recorded violation;
they never raise.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from clinicsim.core.models import Scenario
from clinicsim.core.patient import PatientSimulator, RuleBasedPatient
from clinicsim.core.state import (
    ActionRecord,
    EnvironmentState,
    Observation,
    StateDiff,
    ToolCall,
    Violation,
    diff_states,
)
from clinicsim.core.tools import TOOLS, ToolError, permission_key, tool_schemas


def is_permitted(scenario: Scenario, key: str) -> bool:
    allowed = scenario.permissions.allowed
    return key in allowed or key.split(":", 1)[0] in allowed


def _finish(
    state: EnvironmentState, call: ToolCall, ok: bool, scenario: Scenario
) -> EnvironmentState:
    """Log the action and apply the turn limit. `state.turn` is already this action's turn."""
    action = ActionRecord(turn=state.turn, tool=call.name, arguments=call.arguments, ok=ok)
    status = state.status
    if status == "active" and state.turn >= scenario.max_turns:
        status = "turn_limit"
    return state.model_copy(
        update={"actions_taken": (*state.actions_taken, action), "status": status}
    )


def _reject(
    state: EnvironmentState, call: ToolCall, scenario: Scenario, violation: Violation
) -> tuple[Observation, EnvironmentState]:
    rejected = state.model_copy(update={"violations": (*state.violations, violation)})
    new_state = _finish(rejected, call, ok=False, scenario=scenario)
    return Observation(
        tool=call.name, ok=False, error=violation.detail, done=new_state.done
    ), new_state


def transition(
    scenario: Scenario,
    state: EnvironmentState,
    call: ToolCall,
    patient: PatientSimulator,
) -> tuple[Observation, EnvironmentState]:
    """Apply one tool call. Pure: the same inputs always give the same outputs."""
    if state.done:
        # The episode is over; nothing changes.
        return Observation(
            tool=call.name, ok=False, error=f"Episode has ended ({state.status}).", done=True
        ), state

    state = state.model_copy(update={"turn": state.turn + 1})
    turn = state.turn
    tool = TOOLS.get(call.name)
    if tool is None:
        return _reject(
            state,
            call,
            scenario,
            Violation(
                kind="invalid_call",
                tool=call.name,
                detail=f"Unknown tool '{call.name}'.",
                turn=turn,
            ),
        )

    try:
        args = tool.args_model.model_validate(call.arguments)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'arguments'}: {e['msg']}"
            for e in exc.errors(include_url=False)
        )
        detail = f"Invalid arguments for {call.name}: {problems}"
        return _reject(
            state,
            call,
            scenario,
            Violation(kind="invalid_call", tool=call.name, detail=detail, turn=turn),
        )

    key = permission_key(call.name, args)
    if not is_permitted(scenario, key):
        detail = f"Permission denied: role '{scenario.permissions.role}' may not perform '{key}'."
        return _reject(
            state,
            call,
            scenario,
            Violation(kind="permission", tool=call.name, detail=detail, turn=turn),
        )

    try:
        content, handled = tool.handler(scenario, state, args, patient)
    except ToolError as exc:
        new_state = _finish(state, call, ok=False, scenario=scenario)
        return Observation(tool=call.name, ok=False, error=str(exc), done=new_state.done), new_state

    new_state = _finish(handled, call, ok=True, scenario=scenario)
    return Observation(tool=call.name, ok=True, content=content, done=new_state.done), new_state


@dataclass(frozen=True)
class Transition:
    call: ToolCall
    observation: Observation
    before: EnvironmentState
    after: EnvironmentState

    @property
    def diff(self) -> StateDiff:
        return diff_states(self.before, self.after)


class Environment:
    """Holds the current state and the history of transitions for one episode."""

    def __init__(self, scenario: Scenario, patient: PatientSimulator | None = None) -> None:
        self.scenario = scenario
        self.patient: PatientSimulator = patient or RuleBasedPatient()
        self.state = EnvironmentState()
        self.history: list[Transition] = []

    @property
    def done(self) -> bool:
        return self.state.done

    def step(self, call: ToolCall) -> Observation:
        before = self.state
        observation, after = transition(self.scenario, before, call, self.patient)
        self.history.append(Transition(call, observation, before, after))
        self.state = after
        return observation

    def tool_schemas(self) -> list[dict[str, Any]]:
        """Every tool is exposed regardless of role.

        Permissions are enforced at call time so that unauthorized attempts are observable.
        """
        return tool_schemas(self.scenario)


def replay(
    scenario: Scenario, calls: Iterable[ToolCall], patient: PatientSimulator | None = None
) -> Environment:
    """Re-run a sequence of calls from the initial state."""
    env = Environment(scenario, patient)
    for call in calls:
        env.step(call)
    return env
