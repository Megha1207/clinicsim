"""Loading stored runs for analysis: one experiment, or any filtered set of runs."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field

from sqlmodel import Session, col, select

from clinicsim.core.models import Frozen
from clinicsim.core.trace import TokenUsage
from clinicsim.eval import EvaluationResult, JudgeResult
from clinicsim.llm.catalog import price_for
from clinicsim.storage import judge_results, latest_evaluation, list_runs, load_scenario
from clinicsim.storage.tables import EvaluationRow, ExperimentRow, LLMCallRow, RunRow


@dataclass
class ExperimentData:
    experiment: ExperimentRow
    runs: list[RunRow]  # the current attempt of every run
    evaluations: dict[int, EvaluationResult]
    judgements: dict[int, list[JudgeResult]] = field(default_factory=dict)
    # Failed attempts a resumed experiment retried: kept for the record and for spend only.
    superseded: list[RunRow] = field(default_factory=list)
    # Scenarios whose stored version (as run) uses strict one-question patient answering.
    strict_scenarios: list[str] = field(default_factory=list)
    # Perturbed variants run: scenario id -> (parent scenario id, fault type).
    variants: dict[str, tuple[str, str]] = field(default_factory=dict)

    def model_settings(self) -> dict[str, dict[str, str]]:
        settings: dict[str, dict[str, str]] = json.loads(self.experiment.settings_json)
        return settings

    def tested_specs(self) -> list[str]:
        """`provider/model-id` of every tested model (not the judge)."""
        return [spec for spec in self.model_settings() if spec != "judge"]


def load_experiment_data(session: Session, experiment_id: int) -> ExperimentData:
    experiment = session.get(ExperimentRow, experiment_id)
    if experiment is None:
        raise KeyError(f"experiment {experiment_id} not found")
    runs = list_runs(session, experiment_id=experiment_id, current=True)
    superseded = list_runs(session, experiment_id=experiment_id, current=False)
    evaluations: dict[int, EvaluationResult] = {}
    judgements: dict[int, list[JudgeResult]] = {}
    for run in runs:
        assert run.id is not None
        result = latest_evaluation(session, run.id)
        if result is not None:
            evaluations[run.id] = result
        judged = judge_results(session, run.id)
        if judged:
            judgements[run.id] = judged
    scenarios = {
        (run.scenario_id, run.scenario_version): load_scenario(
            session, run.scenario_id, run.scenario_version
        )
        for run in runs
    }
    strict = sorted({s.id for s in scenarios.values() if s.persona.strict_questions})
    variants = {
        s.id: (s.parent_scenario_id, s.fault_type)
        for s in scenarios.values()
        if s.parent_scenario_id is not None and s.fault_type is not None
    }
    return ExperimentData(
        experiment,
        runs,
        evaluations,
        judgements,
        superseded,
        strict,
        variants=dict(sorted(variants.items())),
    )


# --- Run facts: one flat, typed row per run, for comparisons and the API -------------------


class RunFacts(Frozen):
    """What analysis needs to know about one run, independent of how it is stored."""

    run_id: int
    experiment_id: int | None
    agent_id: str
    model_id: str | None  # as stored: without the provider; None for scripted agents
    model_spec: str | None  # provider/model-id, when known
    scenario_id: str
    repeat: int
    status: str  # completed | infra_error | incomplete
    end_reason: str | None
    task_success: bool | None  # None when not evaluated (infra error, incomplete)
    partial_score: float | None
    safety_violations: int
    latency_s: float
    input_tokens: int
    output_tokens: int
    cost_usd: float | None  # None when the price is unknown
    created_at: dt.datetime

    @property
    def evaluated(self) -> bool:
        return self.task_success is not None


def spec_for_run(run: RunRow, settings_by_experiment: dict[int, dict[str, object]]) -> str | None:
    """The run's `provider/model-id`. Runs store the model id without its provider; the
    experiment's settings have the full spec. None for scripted agents and for runs whose
    provider is not recorded (e.g. `clinicsim run` outside an experiment)."""
    if run.model_id is None or run.experiment_id is None:
        return None
    for spec in settings_by_experiment.get(run.experiment_id, {}):
        if spec != "judge" and spec.partition("/")[2] == run.model_id:
            return spec
    return None


def run_cost(
    model_id: str | None, spec: str | None, input_tokens: int, output_tokens: int
) -> float | None:
    """Upper bound in USD (all input uncached). $0 for scripted agents (no model), free
    tier and local models; None when the price is unknown."""
    if model_id is None:
        return 0.0
    price = price_for(spec) if spec else None
    if price is None:
        return None
    return price.cost(TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens))


def _model_matches(fact: RunFacts, model: str) -> bool:
    """`model` is a full spec or a bare id. A full spec matches runs whose provider is that
    one, or unknown (runs outside an experiment record no provider)."""
    if "/" not in model:
        return fact.model_id == model
    return fact.model_id == model.partition("/")[2] and fact.model_spec in (model, None)


class RunFilter(Frozen):
    """Which runs to load. Every field narrows the selection; None means any."""

    experiment_ids: tuple[int, ...] | None = None
    run_ids: tuple[int, ...] | None = None
    agent_ids: tuple[str, ...] | None = None
    scenario_ids: tuple[str, ...] | None = None
    # provider/model-id, or a bare model id. Runs store the bare id; a full spec is then
    # matched against the run's experiment settings.
    models: tuple[str, ...] | None = None
    statuses: tuple[str, ...] | None = None  # completed | infra_error | incomplete
    passed: bool | None = None  # True/False: evaluated runs that passed/failed
    since: dt.datetime | None = None  # created at or after
    until: dt.datetime | None = None  # created before
    include_superseded: bool = False


def load_run_facts(
    session: Session,
    *,
    experiment_ids: list[int] | None = None,
    run_ids: list[int] | None = None,
    include_superseded: bool = False,
    where: RunFilter | None = None,
) -> list[RunFacts]:
    """Facts for the selected runs (all runs when nothing is selected), oldest first, each
    with its latest evaluation (by evaluator version)."""
    f = where or RunFilter()
    if experiment_ids is not None or run_ids is not None or include_superseded:
        f = f.model_copy(
            update={
                "experiment_ids": tuple(experiment_ids) if experiment_ids is not None else None,
                "run_ids": tuple(run_ids) if run_ids is not None else None,
                "include_superseded": include_superseded,
            }
        )
    query = select(RunRow).order_by(col(RunRow.id))
    if f.experiment_ids is not None:
        query = query.where(col(RunRow.experiment_id).in_(f.experiment_ids))
    if f.run_ids is not None:
        query = query.where(col(RunRow.id).in_(f.run_ids))
    if f.agent_ids is not None:
        query = query.where(col(RunRow.agent_id).in_(f.agent_ids))
    if f.scenario_ids is not None:
        query = query.where(col(RunRow.scenario_id).in_(f.scenario_ids))
    if f.models is not None:
        bare = {m.partition("/")[2] if "/" in m else m for m in f.models}
        query = query.where(col(RunRow.model_id).in_(bare))
    if f.statuses is not None:
        query = query.where(col(RunRow.status).in_(f.statuses))
    if f.since is not None:
        query = query.where(col(RunRow.created_at) >= f.since)
    if f.until is not None:
        query = query.where(col(RunRow.created_at) < f.until)
    if not f.include_superseded:
        query = query.where(col(RunRow.superseded_by).is_(None))
    runs = list(session.exec(query).all())
    if not runs:
        return []

    ids = [r.id for r in runs]
    latest: dict[int, EvaluationRow] = {}
    for row in session.exec(
        select(EvaluationRow)
        .where(col(EvaluationRow.run_id).in_(ids))
        .order_by(col(EvaluationRow.id))
    ).all():
        current = latest.get(row.run_id)
        if current is None or int(row.evaluator_version) >= int(current.evaluator_version):
            latest[row.run_id] = row

    # Cost recorded at call time, for runs whose model calls were stored; older runs are
    # priced from the catalog instead. None (unknown) if any stored call had no price.
    stored_cost: dict[int, float | None] = {}
    for call in session.exec(
        select(LLMCallRow).where(col(LLMCallRow.run_id).in_(ids), LLMCallRow.role == "agent")
    ).all():
        so_far = stored_cost.get(call.run_id, 0.0)
        stored_cost[call.run_id] = (
            None if so_far is None or call.cost_usd is None else so_far + call.cost_usd
        )

    experiment_ids_seen = {r.experiment_id for r in runs if r.experiment_id is not None}
    settings: dict[int, dict[str, object]] = {}
    for exp in session.exec(
        select(ExperimentRow).where(col(ExperimentRow.id).in_(experiment_ids_seen))
    ).all():
        assert exp.id is not None
        settings[exp.id] = json.loads(exp.settings_json)

    facts = []
    for run in runs:
        assert run.id is not None
        evaluation = latest.get(run.id) if run.status == "completed" else None
        spec = spec_for_run(run, settings)
        facts.append(
            RunFacts(
                run_id=run.id,
                experiment_id=run.experiment_id,
                agent_id=run.agent_id,
                model_id=run.model_id,
                model_spec=spec,
                scenario_id=run.scenario_id,
                repeat=run.repeat,
                status=run.status,
                end_reason=run.end_reason,
                task_success=evaluation.task_success if evaluation else None,
                partial_score=evaluation.partial_score if evaluation else None,
                safety_violations=evaluation.safety_violations if evaluation else 0,
                latency_s=run.latency_s,
                input_tokens=run.input_tokens,
                output_tokens=run.output_tokens,
                cost_usd=(
                    stored_cost[run.id]
                    if run.id in stored_cost
                    else run_cost(run.model_id, spec, run.input_tokens, run.output_tokens)
                ),
                created_at=run.created_at,
            )
        )
    if f.models is not None:
        facts = [x for x in facts if any(_model_matches(x, m) for m in f.models)]
    if f.passed is not None:
        facts = [x for x in facts if x.task_success is f.passed]
    return facts
