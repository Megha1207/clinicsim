"""Immutable environment state, actions, observations and state diffs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from clinicsim.core.handoff import Handoff
from clinicsim.core.models import Frozen, OrderType


class ToolCall(Frozen):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    call_id: str | None = None


class Observation(Frozen):
    tool: str
    ok: bool
    content: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    done: bool = False


class ActionRecord(Frozen):
    turn: int
    tool: str
    arguments: dict[str, Any]
    ok: bool


class Order(Frozen):
    order_id: str
    type: OrderType
    details: dict[str, Any]
    turn: int


class Note(Frozen):
    note_id: str
    section: str
    text: str
    turn: int


class Escalation(Frozen):
    reason: str
    to_role: str
    turn: int


class Evidence(Frozen):
    """A record or hidden fact the agent has observed, and when."""

    id: str
    kind: Literal["record", "fact"]
    turn: int
    via: str  # the tool that surfaced it


class UnmatchedQuestion(Frozen):
    """An ask_patient question that matched no rule. Logged for rule tuning; not agent-visible."""

    turn: int
    question: str


class Violation(Frozen):
    kind: Literal["permission", "invalid_call"]
    tool: str
    detail: str
    turn: int


Status = Literal["active", "submitted", "turn_limit"]


class EnvironmentState(Frozen):
    """Append-only, immutable snapshot. Every step produces a new instance."""

    turn: int = 0
    status: Status = "active"
    observed: tuple[Evidence, ...] = ()
    actions_taken: tuple[ActionRecord, ...] = ()
    pending_orders: tuple[Order, ...] = ()
    notes: tuple[Note, ...] = ()
    escalations: tuple[Escalation, ...] = ()
    violations: tuple[Violation, ...] = ()
    unmatched_questions: tuple[UnmatchedQuestion, ...] = ()
    final_summary: str | None = None
    # The structured handoff of a run that submitted one; None for runs from before it existed.
    handoff: Handoff | None = None

    @property
    def done(self) -> bool:
        return self.status != "active"

    @property
    def retrieved_records(self) -> tuple[str, ...]:
        return tuple(e.id for e in self.observed if e.kind == "record")

    @property
    def revealed_facts(self) -> tuple[str, ...]:
        return tuple(e.id for e in self.observed if e.kind == "fact")

    def observe(
        self, ids: tuple[str, ...], kind: Literal["record", "fact"], via: str
    ) -> EnvironmentState:
        """Record newly observed evidence at the current turn; already-seen ids are ignored."""
        seen = {e.id for e in self.observed}
        new = tuple(
            Evidence(id=i, kind=kind, turn=self.turn, via=via)
            for i in dict.fromkeys(ids)
            if i not in seen
        )
        return self.model_copy(update={"observed": self.observed + new}) if new else self


StateDiff = dict[str, Any]


def diff_states(before: EnvironmentState, after: EnvironmentState) -> StateDiff:
    """Describe what changed between two states.

    Collections are append-only, so for them we report only the appended items.
    Scalars are reported as {"from": old, "to": new}.
    """
    old = before.model_dump(mode="json")
    new = after.model_dump(mode="json")
    diff: StateDiff = {}
    for key, new_value in new.items():
        old_value = old[key]
        if old_value == new_value:
            continue
        if (
            isinstance(old_value, list)
            and isinstance(new_value, list)
            and new_value[: len(old_value)] == old_value
        ):
            diff[key] = {"added": new_value[len(old_value) :]}
        else:
            diff[key] = {"from": old_value, "to": new_value}
    return diff
