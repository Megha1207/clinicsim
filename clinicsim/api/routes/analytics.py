"""Analytics across runs: overview charts, two models side by side, and regressions."""

from __future__ import annotations

import datetime as dt
from collections import defaultdict
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from clinicsim.analytics import RunFacts, RunFilter, load_run_facts
from clinicsim.analytics.compare import (
    MatchOn,
    ModelComparison,
    RegressionReport,
    compare,
    regressions,
    stats,
)
from clinicsim.api.deps import SessionDep
from clinicsim.api.routes.runs import RunFilterDep
from clinicsim.api.schemas import GroupStats, Overview

router = APIRouter(prefix="/analytics", tags=["analytics"])


def _model_key(f: RunFacts) -> str:
    return f.model_spec or f.model_id or "scripted"


def _groups(facts: list[RunFacts], key: str) -> list[GroupStats]:
    groups: dict[str, list[RunFacts]] = defaultdict(list)
    for f in facts:
        k = _model_key(f) if key == "model" else f.agent_id if key == "agent" else f.scenario_id
        groups[k].append(f)
    return [GroupStats(key=k, stats=stats(v)) for k, v in sorted(groups.items())]


@router.get("/overview")
def overview(session: SessionDep, where: RunFilterDep) -> Overview:
    """Pass rate, partial score, latency, cost and tokens per model, agent and scenario,
    over the runs matching the filters (the runs page's charts)."""
    facts = load_run_facts(session, where=where)
    return Overview(
        by_model=_groups(facts, "model"),
        by_agent=_groups(facts, "agent"),
        by_scenario=_groups(facts, "scenario"),
    )


class Side:
    """One side of a comparison: runs of a model and/or agent, optionally within one
    experiment or a time window."""

    def __init__(
        self,
        model: str | None,
        agent: str | None,
        experiment_id: int | None,
        since: dt.datetime | None,
        until: dt.datetime | None,
    ) -> None:
        self.model, self.agent, self.experiment_id = model, agent, experiment_id
        self.since, self.until = since, until

    @property
    def empty(self) -> bool:
        return not any((self.model, self.agent, self.experiment_id, self.since, self.until))

    def filter(self, scenarios: list[str] | None) -> RunFilter:
        return RunFilter(
            models=(self.model,) if self.model else None,
            agent_ids=(self.agent,) if self.agent else None,
            experiment_ids=(self.experiment_id,) if self.experiment_id is not None else None,
            scenario_ids=tuple(scenarios) if scenarios else None,
            since=self.since,
            until=self.until,
        )

    def label(self) -> str:
        parts = [p for p in (self.agent or self.model,) if p]
        if self.experiment_id is not None:
            parts.append(f"experiment {self.experiment_id}")
        if self.since or self.until:
            start = self.since.date().isoformat() if self.since else "start"
            end = self.until.date().isoformat() if self.until else "now"
            window = f"{start} to {end}"
            parts.append(window)
        return ", ".join(parts) or "all runs"


def side_a(
    a_model: str | None = None,
    a_agent: str | None = None,
    a_experiment_id: int | None = None,
    a_since: dt.datetime | None = None,
    a_until: dt.datetime | None = None,
) -> Side:
    return Side(a_model, a_agent, a_experiment_id, a_since, a_until)


def side_b(
    b_model: str | None = None,
    b_agent: str | None = None,
    b_experiment_id: int | None = None,
    b_since: dt.datetime | None = None,
    b_until: dt.datetime | None = None,
) -> Side:
    return Side(b_model, b_agent, b_experiment_id, b_since, b_until)


def _require(*sides: Side) -> None:
    if any(side.empty for side in sides):
        raise HTTPException(
            422, "each side needs at least one of: model, agent, experiment_id, since, until"
        )


ScenarioParam = Annotated[list[str] | None, Query()]


@router.get("/compare")
def compare_runs(
    session: SessionDep,
    a: Annotated[Side, Depends(side_a)],
    b: Annotated[Side, Depends(side_b)],
    scenario: ScenarioParam = None,
) -> ModelComparison:
    """Two run sets side by side (`a_*` and `b_*` parameters), on the scenarios both ran.
    Typically two models: `?a_model=gemini/gemini-3.8-flash&b_model=groq/openai/gpt-oss-120b`."""
    _require(a, b)
    return compare(
        load_run_facts(session, where=a.filter(scenario)),
        load_run_facts(session, where=b.filter(scenario)),
        a_label=a.label(),
        b_label=b.label(),
    )


@router.get("/regressions")
def find_regressions(
    session: SessionDep,
    base: Annotated[Side, Depends(side_a)],
    head: Annotated[Side, Depends(side_b)],
    match_on: MatchOn = "agent",
    scenario: ScenarioParam = None,
) -> RegressionReport:
    """What got worse from the base run set (`a_*`) to the head (`b_*`), e.g. two
    experiments: `?a_experiment_id=1&b_experiment_id=2`. `match_on=agent_kind` pairs the
    same agent across models; `scenario` pairs all runs on a scenario."""
    _require(base, head)
    return regressions(
        load_run_facts(session, where=base.filter(scenario)),
        load_run_facts(session, where=head.filter(scenario)),
        match_on=match_on,
    )
