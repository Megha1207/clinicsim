"""Service metadata and health."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from fastapi import APIRouter, Request
from sqlalchemy import text

from clinicsim.api.deps import SessionDep
from clinicsim.api.schemas import Meta
from clinicsim.eval.models import EVALUATOR_VERSION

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


@router.get("/meta")
def meta(request: Request, session: SessionDep) -> Meta:
    bind = session.get_bind()
    return Meta(
        version=VERSION,
        evaluator_version=EVALUATOR_VERSION,
        read_only=request.app.state.read_only,
        demo=request.app.state.demo,
        database=bind.dialect.name,
    )
