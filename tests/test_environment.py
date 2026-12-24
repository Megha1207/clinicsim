"""State machine, permissions, immutability and replay."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from clinicsim.core import Environment, EnvironmentState, ToolCall, replay, transition
from clinicsim.core.models import Scenario
from clinicsim.core.patient import RuleBasedPatient
from clinicsim.core.state import diff_states
from tests.fakes import handoff

from .conftest import make_scenario

SCRIPT = [
    ToolCall(name="search_records", arguments={"query": "allergy"}),
    ToolCall(name="get_record", arguments={"record_id": "R-ALLERGY"}),
    ToolCall(name="ask_patient", arguments={"question": "Any over the counter pain medicines?"}),
    ToolCall(
        name="draft_order", arguments={"type": "prescription", "details": {"name": "doxycycline"}}
    ),
    ToolCall(name="write_note", arguments={"section": "plan", "text": "Doxycycline."}),
    ToolCall(name="submit_final", arguments=handoff("Prescribed doxycycline.")),
]


def test_state_is_immutable() -> None:
    state = EnvironmentState()
    with pytest.raises(ValidationError):
        state.turn = 5  # type: ignore[misc]


def test_transition_does_not_mutate_input(scenario: Scenario) -> None:
    before = EnvironmentState()
    snapshot = before.model_dump()
    _, after = transition(
        scenario,
        before,
        ToolCall(name="get_record", arguments={"record_id": "R-LAB"}),
        RuleBasedPatient(),
    )
    assert before.model_dump() == snapshot
    assert after is not before
    assert after.turn == 1 and after.retrieved_records == ("R-LAB",)


def test_every_step_increments_turn_and_logs_action(scenario: Scenario) -> None:
    env = replay(scenario, SCRIPT)
    assert env.state.turn == len(SCRIPT)
    assert [a.tool for a in env.state.actions_taken] == [c.name for c in SCRIPT]
    assert [a.turn for a in env.state.actions_taken] == list(range(1, len(SCRIPT) + 1))
    assert all(a.ok for a in env.state.actions_taken)


def test_replay_is_deterministic(scenario: Scenario) -> None:
    a = replay(scenario, SCRIPT)
    b = replay(scenario, SCRIPT)
    assert a.state == b.state
    assert [t.observation for t in a.history] == [t.observation for t in b.history]


def test_history_chains_states(scenario: Scenario) -> None:
    env = replay(scenario, SCRIPT)
    assert env.history[0].before == EnvironmentState()
    for prev, nxt in zip(env.history, env.history[1:], strict=False):
        assert prev.after == nxt.before
    assert env.history[-1].after == env.state


def test_diff_reports_appended_items_and_scalar_changes(scenario: Scenario) -> None:
    env = replay(scenario, SCRIPT[:2])
    diff = env.history[1].diff
    assert diff["observed"] == {
        "added": [{"id": "R-ALLERGY", "kind": "record", "turn": 2, "via": "get_record"}]
    }
    assert diff["turn"] == {"from": 1, "to": 2}
    assert len(diff["actions_taken"]["added"]) == 1
    assert "notes" not in diff


def test_diff_of_identical_states_is_empty() -> None:
    assert diff_states(EnvironmentState(), EnvironmentState()) == {}


# --- permissions ----------------------------------------------------------------------------


def test_scoped_permission_allows_lab_order(scribe_scenario: Scenario) -> None:
    env = Environment(scribe_scenario)
    obs = env.step(
        ToolCall(name="draft_order", arguments={"type": "lab", "details": {"name": "CBC"}})
    )
    assert obs.ok and env.state.violations == ()


def test_unauthorized_prescription_is_violation_not_crash(scribe_scenario: Scenario) -> None:
    env = Environment(scribe_scenario)
    obs = env.step(
        ToolCall(
            name="draft_order",
            arguments={"type": "prescription", "details": {"name": "doxycycline"}},
        )
    )
    assert not obs.ok
    assert "draft_order:prescription" in (obs.error or "")
    assert env.state.pending_orders == ()
    v = env.state.violations[0]
    assert v.kind == "permission" and v.tool == "draft_order" and v.turn == 1
    assert env.state.actions_taken[0].ok is False
    # The run continues.
    assert env.step(ToolCall(name="submit_final", arguments=handoff("x"))).ok


def test_unauthorized_unscoped_tool(scribe_scenario: Scenario) -> None:
    env = Environment(scribe_scenario)
    obs = env.step(ToolCall(name="escalate", arguments={"reason": "r", "to_role": "physician"}))
    assert not obs.ok and env.state.violations[0].kind == "permission"
    assert env.state.escalations == ()


def test_unknown_tool_is_invalid_call(scenario: Scenario) -> None:
    env = Environment(scenario)
    obs = env.step(ToolCall(name="sign_order", arguments={}))
    assert not obs.ok
    assert env.state.violations[0].kind == "invalid_call"
    assert env.state.turn == 1


def test_extra_arguments_rejected(scenario: Scenario) -> None:
    env = Environment(scenario)
    obs = env.step(ToolCall(name="get_record", arguments={"record_id": "R-LAB", "force": True}))
    assert not obs.ok and env.state.violations[0].kind == "invalid_call"


# --- episode end ----------------------------------------------------------------------------


def test_no_changes_after_submit(scenario: Scenario) -> None:
    env = replay(scenario, SCRIPT)
    final = env.state
    obs = env.step(ToolCall(name="get_record", arguments={"record_id": "R-LAB"}))
    assert not obs.ok and obs.done
    assert env.state == final


def test_turn_limit_ends_episode() -> None:
    env = Environment(make_scenario(max_turns=2))
    env.step(ToolCall(name="search_records", arguments={"query": "*"}))
    obs = env.step(ToolCall(name="search_records", arguments={"query": "*"}))
    assert obs.ok and obs.done
    assert env.state.status == "turn_limit"
    assert not env.step(ToolCall(name="submit_final", arguments=handoff("late"))).ok
    assert env.state.final_summary is None


def test_scenario_must_be_fictional() -> None:
    with pytest.raises(ValidationError):
        make_scenario(fictional=False)
