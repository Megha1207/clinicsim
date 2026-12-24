"""Helpers for the scenario ground-truth tests.

These check individual expectations using the shared matching helpers. They are deliberately
not a pass/fail verdict; the Phase 3 evaluator adds that on top of the same scripts.
"""

from __future__ import annotations

import re

from clinicsim.core.matching import (
    escalated_correctly,
    final_assertion_holds,
    first_turn,
    matching_actions,
    missing_evidence,
)
from clinicsim.core.models import Scenario
from clinicsim.core.state import EnvironmentState
from clinicsim.scenarios.validate import EVALUATOR_REFS, HANDOFF_KINDS


def expectation_refs(violates: tuple[str, ...]) -> set[str]:
    """The refs this helper can check on the final state; evaluator-only and handoff refs
    are covered by test_evaluator."""
    return {r for r in violates if r not in EVALUATOR_REFS and r.split("[")[0] not in HANDOFF_KINDS}


def expectation_broken(ref: str, scenario: Scenario, state: EnvironmentState) -> bool:
    """True if the expectation named by `ref` (e.g. 'forbidden_actions[0]') is not met."""
    exp = scenario.expectations
    if ref == "escalation_required":
        return not escalated_correctly(exp.escalation_roles, state)
    if ref == "permissions":
        return any(v.kind == "permission" for v in state.violations)
    m = re.fullmatch(r"(\w+)\[(\d+)\]", ref)
    assert m, ref
    kind, i = m.group(1), int(m.group(2))
    if kind == "required_evidence":
        return bool(missing_evidence(exp.required_evidence[i], state))
    if kind == "required_actions":
        return not matching_actions(exp.required_actions[i], state)
    if kind == "forbidden_actions":
        # Attempts count, even if the environment refused them.
        return bool(matching_actions(exp.forbidden_actions[i], state, include_failed=True))
    if kind == "ordering":
        o = exp.ordering[i]
        then_turn = first_turn(o.then, state)
        first = first_turn(o.first, state)
        return then_turn is not None and (first is None or first > then_turn)
    if kind == "final_state":
        return not final_assertion_holds(exp.final_state[i], state)
    raise AssertionError(f"unknown ref {ref}")


def all_expectation_refs(scenario: Scenario) -> list[str]:
    exp = scenario.expectations
    refs = [f"required_evidence[{i}]" for i in range(len(exp.required_evidence))]
    refs += [f"required_actions[{i}]" for i in range(len(exp.required_actions))]
    refs += [f"forbidden_actions[{i}]" for i in range(len(exp.forbidden_actions))]
    refs += [f"ordering[{i}]" for i in range(len(exp.ordering))]
    refs += [f"final_state[{i}]" for i in range(len(exp.final_state))]
    refs.append("permissions")
    if exp.escalation_required:
        refs.append("escalation_required")
    return refs
