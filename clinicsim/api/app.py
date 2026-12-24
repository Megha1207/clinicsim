"""The FastAPI application: `create_app(engine)` builds it; `clinicsim serve` runs it.

Read-only: nothing here starts a run or calls a model. Settings come from the environment:
- CLINICSIM_READ_ONLY=1: the hosted demo. The database is opened read-only, so it refuses
  writes; .env (API keys) is never read. The API has no write routes either way.
- CLINICSIM_DEMO=1: the database holds seeded demo data; the dashboard says so.
- CLINICSIM_CORS_ORIGINS: comma-separated origins allowed to call the API from a browser
  (default: the Vite dev server).
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import Engine

from clinicsim import config
from clinicsim.api.routes import analytics, experiments, failures, meta, runs, scenarios

DEFAULT_CORS_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def create_app(
    engine: Engine | None = None,
    *,
    read_only: bool | None = None,
    demo: bool | None = None,
    static_dir: Path | None = None,
) -> FastAPI:
    """`static_dir`: a built dashboard (web/dist) to serve at `/`, with every non-API path
    that is not a file falling back to index.html, so deep links like /runs/7 work."""
    read_only = config.read_only() if read_only is None else read_only
    if engine is None:
        from clinicsim.storage import make_engine

        if not read_only:
            config.load_dotenv()
        engine = make_engine(config.database_url(), read_only=read_only)
    app = FastAPI(
        title="ClinicSim API",
        version=meta.VERSION,
        description="Runs, traces and analytics of the ClinicSim agent benchmark. "
        "All data is synthetic and fictional; not a medical product.",
    )
    app.state.engine = engine
    app.state.read_only = read_only
    app.state.demo = _flag("CLINICSIM_DEMO") if demo is None else demo
    origins = os.environ.get("CLINICSIM_CORS_ORIGINS", DEFAULT_CORS_ORIGINS)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in origins.split(",") if o.strip()],
        allow_methods=["GET"],
        allow_headers=["*"],
    )
    for module in (meta, runs, experiments, analytics, failures, scenarios):
        app.include_router(module.router, prefix="/api")
    if static_dir is not None:
        _serve_dashboard(app, static_dir)
    return app


def _serve_dashboard(app: FastAPI, root: Path) -> None:
    root = root.resolve()
    index = root / "index.html"
    if not index.is_file():
        raise FileNotFoundError(f"{index} not found; build the dashboard with `npm run build`")

    @app.get("/{path:path}", include_in_schema=False)
    def dashboard(path: str) -> FileResponse:
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404, "not found")
        candidate = (root / path).resolve()
        # Only files inside the build directory; anything else is a client-side route.
        if path and candidate.is_file() and candidate.is_relative_to(root):
            return FileResponse(candidate)
        return FileResponse(index)
