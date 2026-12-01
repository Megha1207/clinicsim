"""Comparisons over sets of runs: two models side by side, and regressions between two
experiments (or any two filtered sets of runs).

Only evaluated runs (status `completed`) count towards pass rates and scores; infra errors
and incomplete runs are counted separately as `excluded`, as everywhere else.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Literal

from clinicsim.analytics.data import RunFacts
from clinicsim.core.models import Frozen

# Below this, a drop in mean partial score with an unchanged pass rate is noise.
PARTIAL_SCORE_TOLERANCE = 0.05


class RunSetStats(Frozen):
    """Aggregates over a set of runs (one side of a comparison, or one scenario on it)."""

    n_runs: int  # evaluated runs
    excluded: int  # infra errors and incomplete runs
    successes: int
    pass_rate: float | None  # None when no run was evaluated
    mean_partial_score: float | None
    mean_latency_s: float | None
    mean_cost_usd: float | None  # None when no run was evaluated or any price is unknown
    total_cost_usd: float | None
    total_input_tokens: int
    total_output_tokens: int
    run_ids: tuple[int, ...]


def stats(facts: Iterable[RunFacts]) -> RunSetStats:
    facts = list(facts)
    evaluated = [f for f in facts if f.evaluated]
    n = len(evaluated)
    successes = sum(1 for f in evaluated if f.task_success)
    costs = [f.cost_usd for f in facts]
    known = all(c is not None for c in costs)
    total_cost = round(sum(c for c in costs if c is not None), 6) if known else None
    return RunSetStats(
        n_runs=n,
        excluded=len(facts) - n,
        successes=successes,
        pass_rate=_round(successes / n) if n else None,
        mean_partial_score=_mean(
            [f.partial_score for f in evaluated if f.partial_score is not None]
        ),
        mean_latency_s=_mean([f.latency_s for f in evaluated]),
        mean_cost_usd=_round(total_cost / len(facts)) if total_cost is not None and facts else None,
        total_cost_usd=total_cost,
        total_input_tokens=sum(f.input_tokens for f in facts),
        total_output_tokens=sum(f.output_tokens for f in facts),
        run_ids=tuple(f.run_id for f in facts),
    )


# --- Two models side by side ---------------------------------------------------------------

Winner = Literal["a", "b", "tie"]


class ScenarioComparison(Frozen):
    scenario_id: str
    a: RunSetStats
    b: RunSetStats
    winner: Winner | None  # None when either side has no evaluated run


class ModelComparison(Frozen):
    a_label: str
    b_label: str
    a: RunSetStats  # over the shared scenarios only
    b: RunSetStats
    scenarios: tuple[ScenarioComparison, ...]  # scenarios both sides ran
    only_a: tuple[str, ...]  # scenarios only one side ran: left out of the totals
    only_b: tuple[str, ...]


def compare(a: list[RunFacts], b: list[RunFacts], *, a_label: str, b_label: str) -> ModelComparison:
    """Compare two sets of runs on the scenarios both ran."""
    by_a = _by_scenario(a)
    by_b = _by_scenario(b)
    shared = sorted(by_a.keys() & by_b.keys())
    rows = []
    for scenario_id in shared:
        sa, sb = stats(by_a[scenario_id]), stats(by_b[scenario_id])
        rows.append(ScenarioComparison(scenario_id=scenario_id, a=sa, b=sb, winner=_winner(sa, sb)))
    return ModelComparison(
        a_label=a_label,
        b_label=b_label,
        a=stats(f for s in shared for f in by_a[s]),
        b=stats(f for s in shared for f in by_b[s]),
        scenarios=tuple(rows),
        only_a=tuple(sorted(by_a.keys() - by_b.keys())),
        only_b=tuple(sorted(by_b.keys() - by_a.keys())),
    )


def _winner(a: RunSetStats, b: RunSetStats) -> Winner | None:
    if a.pass_rate is None or b.pass_rate is None:
        return None
    if a.pass_rate != b.pass_rate:
        return "a" if a.pass_rate > b.pass_rate else "b"
    pa, pb = a.mean_partial_score or 0.0, b.mean_partial_score or 0.0
    if abs(pa - pb) > PARTIAL_SCORE_TOLERANCE:
        return "a" if pa > pb else "b"
    return "tie"


# --- Regressions between two run sets ---------------------------------------------------------

# How runs on the two sides are paired:
# - agent: the same agent id (agent kind and model), e.g. a prompt or scenario change.
# - agent_kind: the same agent kind on any model ("tool_using:*"), e.g. a model upgrade.
# - scenario: all runs on the scenario, whatever the agent.
MatchOn = Literal["agent", "agent_kind", "scenario"]
# no_data: both sides ran it, but one side has no evaluated run (only infra errors).
Change = Literal["regressed", "improved", "unchanged", "new", "missing", "no_data"]


class RegressionRow(Frozen):
    key: str  # what was matched: agent id, agent kind, or "*"
    scenario_id: str
    change: Change
    base: RunSetStats | None  # None for "new"
    head: RunSetStats | None  # None for "missing"
    pass_rate_delta: float | None
    partial_score_delta: float | None


class RegressionReport(Frozen):
    match_on: MatchOn
    rows: tuple[RegressionRow, ...]  # regressed first (worst first), then the rest
    regressed: int
    improved: int
    unchanged: int


def _match_key(fact: RunFacts, match_on: MatchOn) -> str:
    if match_on == "agent":
        return fact.agent_id
    if match_on == "agent_kind":
        return fact.agent_id.partition(":")[0]
    return "*"


def regressions(
    base: list[RunFacts],
    head: list[RunFacts],
    *,
    match_on: MatchOn = "agent",
    tolerance: float = PARTIAL_SCORE_TOLERANCE,
) -> RegressionReport:
    """Which (agent, scenario) pairs got worse from `base` to `head`.

    A pair regressed when its pass rate fell, or when its pass rate held and its mean
    partial score fell by more than `tolerance`; improved is the mirror image. Pairs with no
    evaluated run on one side (only infra errors or incomplete runs) are "no_data".
    """
    groups_base = _group(base, match_on)
    groups_head = _group(head, match_on)
    rows = []
    for key, scenario_id in sorted(groups_base.keys() | groups_head.keys()):
        b = groups_base.get((key, scenario_id))
        h = groups_head.get((key, scenario_id))
        if b is None or h is None:
            sb = stats(b) if b else None
            sh = stats(h) if h else None
            change: Change = "new" if b is None else "missing"
            rows.append(
                RegressionRow(
                    key=key,
                    scenario_id=scenario_id,
                    change=change,
                    base=sb,
                    head=sh,
                    pass_rate_delta=None,
                    partial_score_delta=None,
                )
            )
            continue
        sb, sh = stats(b), stats(h)
        # From the counts, not the rounded rates (2/3 - 1/3 is 0.3333, not 0.3334).
        pass_delta = (
            _round(sh.successes / sh.n_runs - sb.successes / sb.n_runs)
            if sb.n_runs and sh.n_runs
            else None
        )
        partial_delta = _delta(sb.mean_partial_score, sh.mean_partial_score)
        rows.append(
            RegressionRow(
                key=key,
                scenario_id=scenario_id,
                change=_change(pass_delta, partial_delta, tolerance),
                base=sb,
                head=sh,
                pass_rate_delta=pass_delta,
                partial_score_delta=partial_delta,
            )
        )
    order = {"regressed": 0, "improved": 1, "no_data": 2, "new": 3, "missing": 4, "unchanged": 5}
    rows.sort(
        key=lambda r: (
            order[r.change],
            r.pass_rate_delta if r.pass_rate_delta is not None else 0.0,
            r.partial_score_delta if r.partial_score_delta is not None else 0.0,
            r.key,
            r.scenario_id,
        )
    )
    counts = Counter(r.change for r in rows)
    return RegressionReport(
        match_on=match_on,
        rows=tuple(rows),
        regressed=counts["regressed"],
        improved=counts["improved"],
        unchanged=counts["unchanged"],
    )


def _change(pass_delta: float | None, partial_delta: float | None, tolerance: float) -> Change:
    if pass_delta is None:
        return "no_data"
    if pass_delta < 0:
        return "regressed"
    if pass_delta > 0:
        return "improved"
    if partial_delta is not None and partial_delta < -tolerance:
        return "regressed"
    if partial_delta is not None and partial_delta > tolerance:
        return "improved"
    return "unchanged"


# --- Helpers -----------------------------------------------------------------------------------


def _by_scenario(facts: list[RunFacts]) -> dict[str, list[RunFacts]]:
    out: dict[str, list[RunFacts]] = defaultdict(list)
    for f in facts:
        out[f.scenario_id].append(f)
    return out


def _group(facts: list[RunFacts], match_on: MatchOn) -> dict[tuple[str, str], list[RunFacts]]:
    out: dict[tuple[str, str], list[RunFacts]] = defaultdict(list)
    for f in facts:
        out[(_match_key(f, match_on), f.scenario_id)].append(f)
    return out


def _delta(before: float | None, after: float | None) -> float | None:
    if before is None or after is None:
        return None
    return _round(after - before)


def _round(value: float) -> float:
    return round(value, 4)


def _mean(values: list[float]) -> float | None:
    return _round(sum(values) / len(values)) if values else None
