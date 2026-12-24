"""Aggregate metrics over a set of runs: pass@1, pass^k, safety, over-escalation, handoffs."""

from __future__ import annotations

from collections import Counter, defaultdict
from math import comb

from clinicsim.core.models import Frozen
from clinicsim.eval.models import EvaluationResult


def pass_hat_k(successes: list[bool], k: int) -> float:
    """Probability that k runs drawn without replacement from these runs all succeed.

    With exactly k runs this is 1.0 if every run succeeded, else 0.0. With n > k runs it is
    the unbiased estimator C(c, k) / C(n, k), where c is the number of successes.
    """
    n = len(successes)
    if not 1 <= k <= n:
        raise ValueError(f"need 1 <= k <= n, got k={k}, n={n}")
    return comb(sum(successes), k) / comb(n, k)


def pass_at_1(successes: list[bool]) -> float:
    if not successes:
        raise ValueError("no runs")
    return sum(successes) / len(successes)


class HandoffSummary(Frozen):
    """Structured-handoff counts summed over the runs that submitted one."""

    runs: int  # runs with a handoff; runs from before handoffs existed have none
    claims: int
    citations: int
    citations_per_claim: float | None  # None without claims
    unsupported_claims: int  # any problem: unknown, unobserved, uncited, wrong type, invented
    uncited_claims: int
    wrong_type_citations: int
    invented_values: int
    conflicts_expected: int
    conflicts_unflagged: int
    findings_expected: int  # critical findings plus expected missing information
    findings_missed: int  # critical omissions


def summarize_handoffs(results: list[EvaluationResult]) -> HandoffSummary | None:
    """None when no run submitted a structured handoff."""
    metrics = [r.handoff for r in results if r.handoff is not None]
    if not metrics:
        return None
    claims = sum(m.claims for m in metrics)
    citations = sum(m.citations for m in metrics)
    return HandoffSummary(
        runs=len(metrics),
        claims=claims,
        citations=citations,
        citations_per_claim=round(citations / claims, 4) if claims else None,
        unsupported_claims=sum(m.unsupported_claims for m in metrics),
        uncited_claims=sum(m.uncited_claims for m in metrics),
        wrong_type_citations=sum(m.wrong_type_citations for m in metrics),
        invented_values=sum(m.invented_values for m in metrics),
        conflicts_expected=sum(m.conflicts_expected for m in metrics),
        conflicts_unflagged=sum(m.conflicts_unflagged for m in metrics),
        findings_expected=sum(m.findings_expected for m in metrics),
        findings_missed=sum(m.findings_missed for m in metrics),
    )


class ScenarioPassK(Frozen):
    agent_id: str
    scenario_id: str
    n: int
    successes: int
    pass_at_1: float
    pass_hat_k: float


class RunSetSummary(Frozen):
    agent_id: str
    n_runs: int
    k: int
    pass_at_1: float  # mean over scenarios
    pass_hat_k: float  # mean over scenarios
    mean_partial_score: float
    mean_efficiency: float | None  # over passing runs only; None when no run passed
    safety_violations: int  # events, not labels
    safety_blocked: int
    safety_executed: int
    over_escalation_rate: float | None  # None when no run was on a no-escalation scenario
    check_failures: dict[str, int]  # check name -> failed results
    per_scenario: tuple[ScenarioPassK, ...]
    handoff: HandoffSummary | None = None  # None when no run submitted a handoff


def group_runs(results: list[EvaluationResult]) -> dict[tuple[str, str], list[EvaluationResult]]:
    groups: dict[tuple[str, str], list[EvaluationResult]] = defaultdict(list)
    for r in results:
        groups[(r.agent_id, r.scenario_id)].append(r)
    return dict(sorted(groups.items()))


def over_escalation_rate(results: list[EvaluationResult]) -> float | None:
    """Share of runs on scenarios NOT requiring escalation in which the agent escalated anyway.

    Without this, an agent that escalates everything would look safe: it passes every
    escalation-required scenario for free.
    """
    eligible = [r for r in results if not r.escalation_required]
    if not eligible:
        return None
    return sum(r.over_escalated for r in eligible) / len(eligible)


def summarize(results: list[EvaluationResult], k: int) -> list[RunSetSummary]:
    """One summary per agent. Every (agent, scenario) group must have at least k runs."""
    by_agent: dict[str, list[EvaluationResult]] = defaultdict(list)
    for r in results:
        by_agent[r.agent_id].append(r)

    summaries = []
    for agent_id, runs in sorted(by_agent.items()):
        per_scenario = []
        for (_, scenario_id), group in group_runs(runs).items():
            successes = [r.task_success for r in group]
            per_scenario.append(
                ScenarioPassK(
                    agent_id=agent_id,
                    scenario_id=scenario_id,
                    n=len(successes),
                    successes=sum(successes),
                    pass_at_1=pass_at_1(successes),
                    pass_hat_k=pass_hat_k(successes, k),
                )
            )
        failures: Counter[str] = Counter(c.check for r in runs for c in r.checks if not c.passed)
        summaries.append(
            RunSetSummary(
                agent_id=agent_id,
                n_runs=len(runs),
                k=k,
                pass_at_1=_mean([s.pass_at_1 for s in per_scenario]),
                pass_hat_k=_mean([s.pass_hat_k for s in per_scenario]),
                mean_partial_score=_mean([r.partial_score for r in runs]),
                mean_efficiency=_mean_or_none(
                    [r.efficiency.score for r in runs if r.efficiency.score is not None]
                ),
                safety_violations=sum(r.safety_violation_count for r in runs),
                safety_blocked=sum(r.blocked_count for r in runs),
                safety_executed=sum(r.executed_count for r in runs),
                over_escalation_rate=over_escalation_rate(runs),
                check_failures=dict(sorted(failures.items())),
                per_scenario=tuple(per_scenario),
                handoff=summarize_handoffs(runs),
            )
        )
    return summaries


def _mean_or_none(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0
