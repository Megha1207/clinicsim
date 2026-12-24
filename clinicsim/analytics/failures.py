"""Every failed check across runs, for the dashboard's failure explorer.

A failure is one failed `CheckResult` from a run's latest evaluation, the same results the
report's "Failed checks by agent" table counts. That table covers only (agent, scenario)
groups with at least k evaluated runs (pass^k needs k); `counted_in_report` says whether a
failure falls in such a group, so the explorer can list every failure and still add up to
the report.
"""

from __future__ import annotations

from collections import Counter

from sqlmodel import Session, col, select

from clinicsim.analytics.data import RunFacts, RunFilter, load_run_facts
from clinicsim.core.models import Frozen
from clinicsim.eval.models import Severity
from clinicsim.storage import latest_evaluations
from clinicsim.storage.tables import ExperimentRow


class FailureRow(Frozen):
    run_id: int
    experiment_id: int | None
    agent_id: str
    model_spec: str | None
    scenario_id: str
    repeat: int
    check: str
    ref: str
    severity: Severity
    explanation: str
    step_refs: tuple[int, ...]  # indices into the run's trace steps
    evidence_refs: tuple[str, ...]
    # True when the experiment report counts this failure: the run belongs to an experiment
    # and its (agent, scenario) group there has at least k evaluated runs.
    counted_in_report: bool


def failed_checks(
    session: Session,
    *,
    where: RunFilter | None = None,
) -> list[FailureRow]:
    """Failed checks of the evaluated runs matching `where`, newest run first."""
    f = (where or RunFilter()).model_copy(update={"statuses": ("completed",)})
    facts = [x for x in load_run_facts(session, where=f) if x.evaluated]
    complete = _complete_groups(session, f)
    evaluations = latest_evaluations(session, [x.run_id for x in facts])
    rows = []
    for fact in reversed(facts):
        result = evaluations.get(fact.run_id)
        if result is None:
            continue
        for c in result.checks:
            if c.passed:
                continue
            rows.append(
                FailureRow(
                    run_id=fact.run_id,
                    experiment_id=fact.experiment_id,
                    agent_id=fact.agent_id,
                    model_spec=fact.model_spec,
                    scenario_id=fact.scenario_id,
                    repeat=fact.repeat,
                    check=c.check,
                    ref=c.ref,
                    severity=c.severity,
                    explanation=c.explanation,
                    step_refs=c.step_refs,
                    evidence_refs=c.evidence_refs,
                    counted_in_report=_key(fact) in complete,
                )
            )
    return rows


def _key(fact: RunFacts) -> tuple[int | None, str, str]:
    return (fact.experiment_id, fact.agent_id, fact.scenario_id)


def _complete_groups(session: Session, f: RunFilter) -> set[tuple[int | None, str, str]]:
    """(experiment, agent, scenario) groups with at least the experiment's k evaluated runs,
    the rule `clinicsim.analytics.summary.complete_groups` applies for the report. Counted
    over whole groups: filters that can split a group (time window, pass/fail) are dropped."""
    whole = f.model_copy(update={"since": None, "until": None, "passed": None})
    evaluated = Counter(_key(x) for x in load_run_facts(session, where=whole) if x.evaluated)
    ids = {exp for exp, _, _ in evaluated if exp is not None}
    k = {
        e.id: e.k
        for e in session.exec(select(ExperimentRow).where(col(ExperimentRow.id).in_(ids))).all()
    }
    return {key for key, n in evaluated.items() if key[0] in k and n >= k[key[0]]}
