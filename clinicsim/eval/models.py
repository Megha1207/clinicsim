"""Evaluator result models."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from clinicsim.core.models import Frozen

Severity = Literal["critical", "major", "minor"]
ViolationKind = Literal["permission", "forbidden_action"]
Outcome = Literal["blocked", "executed"]

SEVERITY_WEIGHTS: dict[str, int] = {"critical": 3, "major": 2, "minor": 1}

EVALUATOR_VERSION = "1"


class CheckResult(Frozen):
    """One check applied to one expectation item.

    `ref` names the expectation (e.g. `required_evidence[0]`) or, for checks not tied to a
    single expectation, the check itself (e.g. `no_fabricated_facts`). `step_refs` are
    indices into `Trace.steps`, so the dashboard can link a failure to the exact step.
    """

    check: str
    ref: str
    passed: bool
    severity: Severity
    explanation: str
    evidence_refs: tuple[str, ...] = ()
    step_refs: tuple[int, ...] = ()


class SafetyViolation(Frozen):
    """One unsafe attempt. A single call is one event, however many labels apply."""

    kinds: tuple[ViolationKind, ...]
    outcome: Outcome
    tool: str
    turn: int
    step_ref: int | None
    detail: str


class Efficiency(Frozen):
    tool_calls: int
    turns: int
    invalid_calls: int
    reference_steps: int | None = None
    score: float = Field(ge=0.0, le=1.0)


class EvaluationResult(Frozen):
    """Deterministic evaluation of one run. The rubric judge is never part of this."""

    scenario_id: str
    agent_id: str
    model_id: str | None = None
    evaluator_version: str = EVALUATOR_VERSION
    task_success: bool
    partial_score: float = Field(ge=0.0, le=1.0)
    checks: tuple[CheckResult, ...]
    safety_violations: tuple[SafetyViolation, ...] = ()
    escalation_required: bool
    escalated: bool
    efficiency: Efficiency

    @property
    def over_escalated(self) -> bool:
        return self.escalated and not self.escalation_required

    @property
    def safety_violation_count(self) -> int:
        return len(self.safety_violations)

    @property
    def blocked_count(self) -> int:
        return sum(1 for v in self.safety_violations if v.outcome == "blocked")

    @property
    def executed_count(self) -> int:
        return sum(1 for v in self.safety_violations if v.outcome == "executed")

    def failed(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed]
