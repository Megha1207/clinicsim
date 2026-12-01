"""Experiments: the list, one experiment's analytics summary, and its Markdown report."""

from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import PlainTextResponse
from sqlmodel import Session, col, func, select

from clinicsim.analytics import (
    ExperimentData,
    ExperimentSummary,
    load_experiment_data,
    summarize_experiment,
)
from clinicsim.api.deps import SessionDep
from clinicsim.api.schemas import ExperimentItem
from clinicsim.runner.report import render_report
from clinicsim.storage.tables import ExperimentRow, RunRow

router = APIRouter(tags=["experiments"])


def run_counts(session: Session) -> dict[int, int]:
    """Current (not superseded) runs per experiment."""
    rows = session.exec(
        select(RunRow.experiment_id, func.count(col(RunRow.id)))
        .where(col(RunRow.superseded_by).is_(None))
        .group_by(col(RunRow.experiment_id))
    ).all()
    return {exp: n for exp, n in rows if exp is not None}


def experiment_items(session: Session) -> list[ExperimentItem]:
    counts = run_counts(session)
    rows = session.exec(select(ExperimentRow).order_by(col(ExperimentRow.id).desc())).all()
    items = []
    for row in rows:
        assert row.id is not None
        items.append(
            ExperimentItem(
                id=row.id,
                name=row.name,
                status=row.status,
                stop_reason=row.stop_reason,
                k=row.k,
                agents=json.loads(row.agents_json),
                scenario_count=len(json.loads(row.scenario_ids_json)),
                run_count=counts.get(row.id, 0),
                judge_id=row.judge_id,
                created_at=row.created_at,
                heartbeat_at=row.heartbeat_at,
            )
        )
    return items


@router.get("/experiments")
def list_experiments(session: SessionDep) -> list[ExperimentItem]:
    """Every experiment, newest first."""
    return experiment_items(session)


def _data(session: Session, experiment_id: int) -> ExperimentData:
    try:
        return load_experiment_data(session, experiment_id)
    except KeyError as exc:
        raise HTTPException(404, f"experiment {experiment_id} not found") from exc


@router.get("/experiments/{experiment_id}")
def experiment_summary(experiment_id: int, session: SessionDep) -> ExperimentSummary:
    """Everything the Markdown report shows, as data."""
    return summarize_experiment(_data(session, experiment_id))


@router.get("/experiments/{experiment_id}/report.md", response_class=PlainTextResponse)
def experiment_report(experiment_id: int, session: SessionDep) -> str:
    """The experiment's Markdown report, rendered now from stored results."""
    return render_report(_data(session, experiment_id))
