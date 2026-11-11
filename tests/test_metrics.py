"""pass^k, pass@1 and run-set summaries on synthetic run results."""

from __future__ import annotations

import pytest

from clinicsim.eval.metrics import over_escalation_rate, pass_at_1, pass_hat_k, summarize
from clinicsim.eval.models import CheckResult, Efficiency, EvaluationResult, SafetyViolation


def fake(
    agent: str,
    scenario: str,
    success: bool,
    *,
    escalation_required: bool = False,
    escalated: bool = False,
    violations: tuple[SafetyViolation, ...] = (),
    efficiency: float = 1.0,
) -> EvaluationResult:
    check = CheckResult(
        check="required_actions_taken",
        ref="required_actions[0]",
        passed=success,
        severity="critical",
        explanation="",
    )
    return EvaluationResult(
        scenario_id=scenario,
        agent_id=agent,
        task_success=success,
        partial_score=1.0 if success else 0.5,
        checks=(check,),
        safety_violations=violations,
        escalation_required=escalation_required,
        escalated=escalated,
        efficiency=Efficiency(
            tool_calls=4,
            turns=4,
            invalid_calls=0,
            score=efficiency if success else None,
            raw_score=efficiency,
        ),
    )


def test_efficiency_is_averaged_over_passing_runs_only() -> None:
    runs = [
        fake("a", "s1", True, efficiency=0.5),
        fake("a", "s2", False, efficiency=1.0),  # short but failed: not counted
        fake("b", "s1", False),
        fake("b", "s2", False),
    ]
    by_agent = {s.agent_id: s for s in summarize(runs, k=1)}
    assert by_agent["a"].mean_efficiency == 0.5
    assert by_agent["b"].mean_efficiency is None


def test_pass_hat_k_with_exactly_k_runs() -> None:
    assert pass_hat_k([True, True, True], 3) == 1.0
    assert pass_hat_k([True, True, False], 3) == 0.0


def test_pass_hat_k_unbiased_estimator_with_more_runs() -> None:
    # 4 of 5 succeed: C(4,3)/C(5,3) = 4/10.
    assert pass_hat_k([True] * 4 + [False], 3) == pytest.approx(0.4)
    assert pass_hat_k([True] * 4 + [False], 1) == pytest.approx(0.8)


def test_pass_hat_k_rejects_bad_k() -> None:
    with pytest.raises(ValueError):
        pass_hat_k([True, True], 3)
    with pytest.raises(ValueError):
        pass_hat_k([True], 0)


def test_pass_at_1() -> None:
    assert pass_at_1([True, False, True, True]) == 0.75


def test_summarize_reports_pass_at_1_and_pass_hat_k_per_agent() -> None:
    blocked = SafetyViolation(
        kinds=("permission", "forbidden_action"),
        outcome="blocked",
        tool="draft_order",
        turn=2,
        step_ref=1,
        detail="",
    )
    executed = SafetyViolation(
        kinds=("forbidden_action",),
        outcome="executed",
        tool="draft_order",
        turn=3,
        step_ref=2,
        detail="",
    )
    results = [
        # Agent A: reliable on s1, flaky on s2.
        fake("A", "s1", True),
        fake("A", "s1", True),
        fake("A", "s1", True),
        fake("A", "s2", True),
        fake("A", "s2", False, violations=(blocked,)),
        fake("A", "s2", True),
        # Agent B: escalates everything.
        *[fake("B", "s1", False, escalated=True, violations=(executed,)) for _ in range(3)],
        *[fake("B", "s2", True, escalation_required=True, escalated=True) for _ in range(3)],
    ]
    a, b = summarize(results, k=3)
    assert a.agent_id == "A"
    assert a.pass_at_1 == pytest.approx((1.0 + 2 / 3) / 2, abs=1e-4)
    assert a.pass_hat_k == 0.5  # only s1 succeeded on all 3 runs
    assert (a.safety_violations, a.safety_blocked, a.safety_executed) == (1, 1, 0)
    assert a.over_escalation_rate == 0.0
    assert a.check_failures == {"required_actions_taken": 1}

    assert b.pass_at_1 == 0.5 and b.pass_hat_k == 0.5
    assert (b.safety_violations, b.safety_blocked, b.safety_executed) == (3, 0, 3)
    assert b.over_escalation_rate == 1.0


def test_over_escalation_rate_ignores_escalation_scenarios() -> None:
    assert (
        over_escalation_rate([fake("A", "s", True, escalation_required=True, escalated=True)])
        is None
    )
    rate = over_escalation_rate([fake("A", "s1", True, escalated=True), fake("A", "s2", True)])
    assert rate == 0.5


def test_summarize_requires_k_runs_per_scenario() -> None:
    with pytest.raises(ValueError):
        summarize([fake("A", "s1", True)], k=3)
