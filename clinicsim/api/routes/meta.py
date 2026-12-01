"""Service metadata and health."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from fastapi import APIRouter, Request
from sqlalchemy import text
from sqlmodel import col, select

from clinicsim.api.deps import SessionDep
from clinicsim.api.schemas import Meta
from clinicsim.demo.seed import DEMO_PREFIX
from clinicsim.eval.models import EVALUATOR_VERSION
from clinicsim.storage.tables import ExperimentRow

try:
    VERSION = version("clinicsim")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    VERSION = "0.0.0"

router = APIRouter(tags=["meta"])


@router.get("/health")
def health(session: SessionDep) -> dict[str, str]:
    """Liveness and database reachability."""
    session.exec(text("SELECT 1"))  # type: ignore[call-overload]
    return {"status": "ok"}


def _has_demo_data(session: SessionDep) -> bool:
    found = session.exec(
        select(ExperimentRow.id).where(col(ExperimentRow.name).startswith(DEMO_PREFIX)).limit(1)
    ).first()
    return found is not None


@router.get("/meta")
def meta(request: Request, session: SessionDep) -> Meta:
    bind = session.get_bind()
    return Meta(
        version=VERSION,
        evaluator_version=EVALUATOR_VERSION,
        read_only=request.app.state.read_only,
        demo=request.app.state.demo or _has_demo_data(session),
        database=bind.dialect.name,
    )
