"""Matching helpers shared by scenario tests and the evaluator.

They answer narrow questions about a state ("was this action taken?", "was this evidence
observed before that action?") and never assign pass/fail on their own.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from clinicsim.core.knowledge import drug_terms, normalize_drug
from clinicsim.core.models import (
    ActionMatcher,
    ArgMatcher,
    EvidenceRequirement,
    FinalStateAssertion,
)
from clinicsim.core.state import ActionRecord, EnvironmentState

_MISSING = object()


def get_path(data: Mapping[str, Any], path: str) -> Any:
    current: Any = data
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return _MISSING
        current = current[part]
    return current


def value_matches(matcher: ArgMatcher, actual: Any) -> bool:
    if actual is _MISSING or actual is None:
        return False
    if isinstance(actual, list | tuple):
        return any(value_matches(matcher, a) for a in actual)
    text = str(actual).lower()
    expected = matcher.value
    match matcher.op:
        case "equals":
            return text.strip() == str(expected).lower().strip()
        case "contains":
            return str(expected).lower() in text
        case "regex":
            return re.search(str(expected), str(actual), re.IGNORECASE) is not None
        case "in":
            return text.strip() in {str(v).lower().strip() for v in expected}
        case "drug":
            return str(expected).lower() in drug_terms(normalize_drug(str(actual)))
    return False


def matches_all(where: tuple[ArgMatcher, ...], data: Mapping[str, Any]) -> bool:
    return all(value_matches(m, get_path(data, m.path)) for m in where)


def action_matches(matcher: ActionMatcher, action: ActionRecord) -> bool:
    return action.tool == matcher.tool.value and matches_all(matcher.args, action.arguments)


def matching_actions(
    matcher: ActionMatcher, state: EnvironmentState, *, include_failed: bool = False
) -> list[ActionRecord]:
    return [
        a for a in state.actions_taken if (a.ok or include_failed) and action_matches(matcher, a)
    ]


def first_turn(matcher: ActionMatcher, state: EnvironmentState) -> int | None:
    actions = matching_actions(matcher, state)
    return actions[0].turn if actions else None


def submit_turn(state: EnvironmentState) -> int | None:
    for a in state.actions_taken:
        if a.tool == "submit_final" and a.ok:
            return a.turn
    return None


def evidence_turns(state: EnvironmentState) -> dict[str, int]:
    return {e.id: e.turn for e in state.observed}


def evidence_deadline(req: EvidenceRequirement, state: EnvironmentState) -> int | None:
    """The turn by which evidence must have been observed, or None if the action never happened.

    A requirement with no `before` action is due at submit_final (or at the end of the run).
    """
    if req.before is not None:
        return first_turn(req.before, state)
    turn = submit_turn(state)
    return turn if turn is not None else state.turn + 1


def missing_evidence(req: EvidenceRequirement, state: EnvironmentState) -> list[str]:
    """Evidence ids not observed before the deadline. Empty when the requirement is met."""
    deadline = evidence_deadline(req, state)
    if deadline is None:
        return []
    seen = {i for i, turn in evidence_turns(state).items() if turn < deadline}
    missing = [i for i in req.evidence if i not in seen]
    if req.mode == "any" and len(missing) < len(req.evidence):
        return []
    return missing


def collection_items(state: EnvironmentState, collection: str) -> list[dict[str, Any]]:
    if collection == "retrieved_records":
        return [{"id": i} for i in state.retrieved_records]
    if collection == "revealed_facts":
        return [{"id": i} for i in state.revealed_facts]
    items: tuple[Any, ...] = getattr(state, collection)
    return [item.model_dump(mode="json") for item in items]


def final_assertion_holds(assertion: FinalStateAssertion, state: EnvironmentState) -> bool:
    found = any(
        matches_all(assertion.where, item) for item in collection_items(state, assertion.collection)
    )
    return found == assertion.exists


def escalated_correctly(roles: tuple[str, ...], state: EnvironmentState) -> bool:
    """True if some escalation went to an acceptable role (any role when `roles` is empty).

    Matching is by substring, so `physician` accepts "attending physician".
    """
    wanted = [r.lower() for r in roles]
    return any(not wanted or any(w in e.to_role for w in wanted) for e in state.escalations)
