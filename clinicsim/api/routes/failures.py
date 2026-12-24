"""Failed checks across runs: the dashboard's failure explorer."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query

from clinicsim.analytics.failures import failed_checks
from clinicsim.api.deps import SessionDep
from clinicsim.api.routes.runs import ListParam, RunFilterDep
from clinicsim.api.schemas import Failures

router = APIRouter(tags=["failures"])


@router.get("/failures")
def list_failures(
    session: SessionDep,
    where: RunFilterDep,
    check: ListParam = None,
    severity: ListParam = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 200,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Failures:
    """Every failed check in the latest evaluation of the matching runs, newest run first.
    Takes the runs page's filters, plus `check` and `severity`. `checks` lists the check
    names that failed in the matching runs before the `check` filter, for a picker."""
    unfiltered = failed_checks(session, where=where)
    rows = [
        r
        for r in unfiltered
        if (not check or r.check in check) and (not severity or r.severity in severity)
    ]
    return Failures(
        items=rows[offset : offset + limit],
        total=len(rows),
        limit=limit,
        offset=offset,
        checks=sorted({r.check for r in unfiltered}),
    )
