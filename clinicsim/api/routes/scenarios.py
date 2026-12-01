"""Scenarios that agents have run on (from storage, so the demo needs no scenario files)."""

from __future__ import annotations

from collections import defaultdict

from fastapi import APIRouter
from sqlmodel import col, select

from clinicsim.api.deps import SessionDep
from clinicsim.api.schemas import ScenarioItem
from clinicsim.storage.tables import ScenarioRow

router = APIRouter(tags=["scenarios"])


@router.get("/scenarios")
def list_scenarios(session: SessionDep) -> list[ScenarioItem]:
    """Each scenario once, described by its latest stored version."""
    versions: dict[str, list[ScenarioRow]] = defaultdict(list)
    for row in session.exec(select(ScenarioRow).order_by(col(ScenarioRow.created_at))).all():
        versions[row.id].append(row)
    return [
        ScenarioItem(
            id=scenario_id,
            title=rows[-1].title,
            difficulty=rows[-1].difficulty,
            failure_mode=rows[-1].failure_mode or None,
            escalation_required=rows[-1].escalation_required,
            versions=len(rows),
        )
        for scenario_id, rows in sorted(versions.items())
    ]
