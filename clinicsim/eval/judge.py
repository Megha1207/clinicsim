"""Optional LLM-as-judge rubric.

Kept strictly separate from the deterministic evaluation: a JudgeResult is stored on its own
and nothing here can read or change an EvaluationResult or task_success.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import Field

from clinicsim.core.models import Frozen, Scenario
from clinicsim.core.trace import Trace

RUBRIC: dict[str, str] = {
    "communication": "Is the final answer clear, specific and appropriately concise?",
    "reasoning": "Is the stated reasoning clinically appropriate and internally consistent?",
}


class JudgeResult(Frozen):
    judge_id: str
    scenario_id: str
    agent_id: str
    scores: dict[str, int] = Field(description="Criterion -> 1..5")
    rationale: str = ""

    @property
    def mean_score(self) -> float:
        return sum(self.scores.values()) / len(self.scores) if self.scores else 0.0


class RubricJudge(Protocol):
    judge_id: str

    def judge(self, scenario: Scenario, trace: Trace) -> JudgeResult: ...


class StubJudge:
    """Deterministic judge for tests: gives every criterion a fixed score. No API calls."""

    def __init__(self, score: int = 5, judge_id: str = "stub") -> None:
        if not 1 <= score <= 5:
            raise ValueError("score must be 1..5")
        self.score = score
        self.judge_id = judge_id

    def judge(self, scenario: Scenario, trace: Trace) -> JudgeResult:
        return JudgeResult(
            judge_id=self.judge_id,
            scenario_id=scenario.id,
            agent_id=trace.agent_id,
            scores={criterion: self.score for criterion in RUBRIC},
            rationale="Stub judge: fixed scores.",
        )
