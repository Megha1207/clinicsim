"""The FastAPI application: `create_app(engine)` builds it; `clinicsim serve` runs it.

Read-only: nothing here starts a run or calls a model. Settings come from the environment:
- CLINICSIM_READ_ONLY=1: tells the dashboard to hide actions that change data (job
  submission arrives in a later phase; this API has none yet).
- CLINICSIM_DEMO=1: the database holds seeded demo data; the dashboard says so.
- CLINICSIM_CORS_ORIGINS: comma-separated origins allowed to call the API from a browser
  (default: the Vite dev server).
"""

from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import Engine

from clinicsim import config
from clinicsim.api.routes import analytics, experiments, meta, runs, scenarios

DEFAULT_CORS_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def create_app(
    engine: Engine | None = None, *, read_only: bool | None = None, demo: bool | None = None
) -> FastAPI:
    if engine is None:
        from clinicsim.storage import make_engine

        config.load_dotenv()
        engine = make_engine(config.database_url())
    app = FastAPI(
        title="ClinicSim API",
        version=meta.VERSION,
        description="Runs, traces and analytics of the ClinicSim agent benchmark. "
        "All data is synthetic and fictional; not a medical product.",
    )
    app.state.engine = engine
    app.state.read_only = _flag("CLINICSIM_READ_ONLY") if read_only is None else read_only
    app.state.demo = _flag("CLINICSIM_DEMO") if demo is None else demo
    origins = os.environ.get("CLINICSIM_CORS_ORIGINS", DEFAULT_CORS_ORIGINS)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in origins.split(",") if o.strip()],
        allow_methods=["GET"],
        allow_headers=["*"],
    )
    for module in (meta, runs, experiments, analytics, scenarios):
        app.include_router(module.router, prefix="/api")
    return app
