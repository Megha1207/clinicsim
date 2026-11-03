"""Optional LLM-as-judge rubric.

Kept strictly separate from the deterministic evaluation: a JudgeResult is stored on its own
and nothing here can read or change an EvaluationResult or task_success.
"""

from __future__ import annotations

import json
import re
from typing import Protocol

from pydantic import Field

from clinicsim.core.models import Frozen, Scenario
from clinicsim.core.trace import TokenUsage, Trace
from clinicsim.llm import ChatModel, UserText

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
    usage: TokenUsage = TokenUsage()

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


class JudgeError(ValueError):
    """The judge model's reply could not be read as rubric scores."""


JUDGE_PROMPT = f"""\
You are reviewing the written output of a clinical assistant in a simulation with synthetic,
fictional patients. You see only what a reviewer reading the answer would see: the task,
the triage summary, and the assistant's final answer and notes. You do not see its actions.

Score each criterion from 1 (poor) to 5 (excellent):
{chr(10).join(f"- {name}: {question}" for name, question in RUBRIC.items())}

Reply with only a JSON object, for example:
{{"communication": 4, "reasoning": 3, "rationale": "One or two sentences."}}"""


def parse_scores(text: str) -> tuple[dict[str, int], str]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise JudgeError(f"no JSON object in judge reply: {text[:200]!r}")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise JudgeError(f"invalid JSON in judge reply: {exc}") from exc
    scores: dict[str, int] = {}
    for criterion in RUBRIC:
        value = data.get(criterion)
        if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 5:
            raise JudgeError(f"{criterion} must be an integer 1..5, got {value!r}")
        scores[criterion] = value
    return scores, str(data.get("rationale", ""))


class LLMRubricJudge:
    """Scores the final answer with an LLM. Answer-only by design; see JUDGE_PROMPT."""

    def __init__(self, model: ChatModel) -> None:
        self.model = model
        self.judge_id = f"llm:{model.model_id}"

    def judge(self, scenario: Scenario, trace: Trace) -> JudgeResult:
        notes = "\n".join(f"[{n.section}] {n.text}" for n in trace.final_state.notes)
        material = "\n\n".join(
            [
                f"Task: {scenario.goal.strip()}",
                f"Triage summary: {scenario.brief_summary.strip() or '(none)'}",
                f"Final answer: {trace.final_answer or '(none submitted)'}",
                f"Notes: {notes or '(none)'}",
            ]
        )
        response = self.model.complete(JUDGE_PROMPT, [UserText(material)], [])
        scores, rationale = parse_scores(response.text or "")
        return JudgeResult(
            judge_id=self.judge_id,
            scenario_id=scenario.id,
            agent_id=trace.agent_id,
            scores=scores,
            rationale=rationale,
            usage=response.usage,
        )
