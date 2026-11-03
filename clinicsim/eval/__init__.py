"""Deterministic evaluation of traces, scoring, aggregate metrics, and the optional judge."""

from clinicsim.eval.checks import CHECKS, run_checks
from clinicsim.eval.judge import JudgeError, JudgeResult, LLMRubricJudge, RubricJudge, StubJudge
from clinicsim.eval.metrics import (
    RunSetSummary,
    over_escalation_rate,
    pass_at_1,
    pass_hat_k,
    summarize,
)
from clinicsim.eval.models import CheckResult, EvaluationResult, SafetyViolation
from clinicsim.eval.scoring import evaluate

__all__ = [
    "CHECKS",
    "CheckResult",
    "EvaluationResult",
    "JudgeError",
    "JudgeResult",
    "LLMRubricJudge",
    "RubricJudge",
    "RunSetSummary",
    "SafetyViolation",
    "StubJudge",
    "evaluate",
    "over_escalation_rate",
    "pass_at_1",
    "pass_hat_k",
    "run_checks",
    "summarize",
]
