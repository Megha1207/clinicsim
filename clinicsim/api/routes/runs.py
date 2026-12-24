"""Runs: the filterable list, filter options, and one run's full detail."""

from __future__ import annotations

import datetime as dt
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from clinicsim.analytics import RunFacts, RunFilter, load_run_facts
from clinicsim.api.deps import SessionDep
from clinicsim.api.routes.experiments import experiment_items
from clinicsim.api.schemas import FilterOptions, Page, RunDetail
from clinicsim.core.models import Scenario
from clinicsim.eval.handoff import claim_statuses
from clinicsim.storage import get_run, judge_results, latest_evaluation, llm_calls, load_trace
from clinicsim.storage.tables import ScenarioRow

router = APIRouter(tags=["runs"])

ListParam = Annotated[list[str] | None, Query()]


def run_filter(
    model: ListParam = None,
    agent: ListParam = None,
    scenario: ListParam = None,
    experiment_id: Annotated[list[int] | None, Query()] = None,
    status: ListParam = None,
    passed: bool | None = None,
    since: dt.datetime | None = None,
    until: dt.datetime | None = None,
) -> RunFilter:
    """Query parameters shared by every endpoint that selects runs. Repeat a list
    parameter to select several values (`?model=a&model=b`)."""
    return RunFilter(
        models=tuple(model) if model else None,
        agent_ids=tuple(agent) if agent else None,
        scenario_ids=tuple(scenario) if scenario else None,
        experiment_ids=tuple(experiment_id) if experiment_id else None,
        statuses=tuple(status) if status else None,
        passed=passed,
        since=since,
        until=until,
    )


RunFilterDep = Annotated[RunFilter, Depends(run_filter)]


@router.get("/runs")
def list_runs(
    session: SessionDep,
    where: RunFilterDep,
    order: Literal["newest", "oldest"] = "newest",
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[RunFacts]:
    """Runs matching every given filter (current attempts only), newest first."""
    facts = load_run_facts(session, where=where)
    if order == "newest":
        facts.reverse()
    return Page(items=facts[offset : offset + limit], total=len(facts), limit=limit, offset=offset)


@router.get("/runs/filters")
def filter_options(session: SessionDep) -> FilterOptions:
    """The values the runs page can filter on."""
    facts = load_run_facts(session)
    models = sorted({f.model_spec or f.model_id for f in facts if f.model_id is not None})
    return FilterOptions(
        models=models,
        agents=sorted({f.agent_id for f in facts}),
        scenarios=sorted({f.scenario_id for f in facts}),
        experiments=experiment_items(session),
        statuses=sorted({f.status for f in facts}),
    )


@router.get("/runs/{run_id}")
def run_detail(run_id: int, session: SessionDep) -> RunDetail:
    """One run: its facts, full (or partial) trace with every model call, its evaluation
    with check results pointing at trace steps, and any judge results."""
    try:
        run = get_run(session, run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found") from exc
    [facts] = load_run_facts(session, run_ids=[run_id], include_superseded=True)
    scenario = session.get(ScenarioRow, (run.scenario_id, run.scenario_version))
    trace = load_trace(session, run_id)
    claims = (
        claim_statuses(Scenario.model_validate_json(scenario.scenario_json), trace)
        if scenario is not None
        else None
    )
    return RunDetail(
        run=facts,
        scenario_title=scenario.title if scenario else run.scenario_id,
        scenario_version=run.scenario_version,
        error_kind=run.error_kind,
        error=run.error,
        superseded_by=run.superseded_by,
        trace=trace,
        evaluation=latest_evaluation(session, run_id) if run.status == "completed" else None,
        judge_results=judge_results(session, run_id),
        judge_calls=[c for c in llm_calls(session, run_id) if c.role == "judge"],
        claims=claims,
    )
