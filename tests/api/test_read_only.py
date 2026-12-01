"""The hosted demo's guarantees: the database refuses writes, the API has only read routes,
no model SDK is loaded, no API key is read, and the built dashboard is served with deep
links working."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlmodel import Session

from clinicsim.api import create_app
from clinicsim.storage import make_engine
from tests.report_fixture import build_experiment

ROOT = Path(__file__).parent.parent.parent


@pytest.fixture(scope="module")
def db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path: Path = tmp_path_factory.mktemp("ro") / "demo.db"
    with Session(make_engine(f"sqlite:///{path}")) as session:
        build_experiment(session)
    return path


@pytest.fixture(scope="module")
def dist(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root: Path = tmp_path_factory.mktemp("dist")
    (root / "assets").mkdir()
    (root / "index.html").write_text("<!doctype html><div id=root></div>")
    (root / "assets" / "app.js").write_text("console.log(1)")
    return root


@pytest.fixture(scope="module")
def client(db_path: Path, dist: Path) -> Iterator[TestClient]:
    engine = make_engine(f"sqlite:///{db_path}", read_only=True)
    with TestClient(create_app(engine, read_only=True, static_dir=dist)) as c:
        yield c


def test_the_database_itself_refuses_writes(db_path: Path) -> None:
    engine = make_engine(f"sqlite:///{db_path}", read_only=True)
    with engine.begin() as conn:
        assert conn.execute(text("SELECT count(*) FROM runs")).scalar() == 26
    with pytest.raises(OperationalError, match="readonly"), engine.begin() as conn:
        conn.execute(text("UPDATE experiments SET name = 'x'"))
    with pytest.raises(OperationalError, match="readonly"), engine.begin() as conn:
        conn.execute(text("DELETE FROM runs"))


def test_read_only_refuses_a_database_that_needs_migrating(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    engine = make_engine(f"sqlite:///{path}")
    with engine.begin() as conn:
        conn.execute(text("UPDATE alembic_version SET version_num = '0001'"))
    with pytest.raises(RuntimeError, match="migrate it"):
        make_engine(f"sqlite:///{path}", read_only=True)
    with pytest.raises(FileNotFoundError):
        make_engine(f"sqlite:///{tmp_path / 'missing.db'}", read_only=True)


def test_the_api_has_only_read_routes(client: TestClient) -> None:
    methods = {
        method
        for route in client.app.routes  # type: ignore[attr-defined]
        if isinstance(route, APIRoute)
        for method in route.methods
    }
    assert methods == {"GET"}
    for method in ("post", "put", "patch", "delete"):
        assert getattr(client, method)("/api/runs").status_code == 405
    assert client.get("/api/meta").json()["read_only"] is True


@pytest.mark.parametrize("path", ["/", "/runs/3", "/compare", "/regressions", "/experiments"])
def test_dashboard_routes_serve_the_app(client: TestClient, path: str) -> None:
    response = client.get(path)
    assert response.status_code == 200 and "id=root" in response.text


def test_static_files_are_served_and_nothing_outside_the_build(client: TestClient) -> None:
    assert client.get("/assets/app.js").text == "console.log(1)"
    # A path that escapes the build directory falls back to the app, never the file.
    for path in ("/../pyproject.toml", "/%2e%2e/pyproject.toml", "/assets/../../demo.db"):
        response = client.get(path)
        assert "[project]" not in response.text and "SQLite" not in response.text
    # Unknown API paths stay JSON 404s rather than the app's HTML.
    response = client.get("/api/nope")
    assert response.status_code == 404 and response.headers["content-type"].startswith(
        "application/json"
    )


SPY = r"""
import json, os, sys

class Spy(dict):
    def __init__(self, data):
        super().__init__(data)
        self.read = set()
    def _note(self, key):
        if "KEY" in str(key).upper() or "TOKEN" in str(key).upper():
            self.read.add(key)
    def __getitem__(self, key):
        self._note(key)
        return super().__getitem__(key)
    def get(self, key, default=None):
        self._note(key)
        return super().get(key, default)

spy = Spy(os.environ)
os.environ = spy

from pathlib import Path
from fastapi.testclient import TestClient
from clinicsim.api import create_app

client = TestClient(create_app(static_dir=None))
bodies = []
for path in ["/api/health", "/api/meta", "/api/runs?limit=500", "/api/runs/filters",
             "/api/experiments", "/api/experiments/1", "/api/experiments/1/report.md",
             "/api/analytics/overview", "/api/scenarios", "/openapi.json",
             "/api/analytics/compare?a_model=openai/gpt-5.5&b_model=gemini/gemini-3.8-flash",
             "/api/analytics/regressions?a_model=openai/gpt-5.5&b_model=ollama/qwen3:8b"]:
    response = client.get(path)
    assert response.status_code == 200, (path, response.text)
    bodies.append(response.text)
for run_id in range(1, 27):
    response = client.get(f"/api/runs/{run_id}")
    assert response.status_code == 200, run_id
    bodies.append(response.text)
print(json.dumps({
    "canary_leaked": any("canary-secret" in b for b in bodies),
    "keys_read": sorted(spy.read),
    # The model SDKs and ClinicSim's provider adapters. (An HTTP client library is loaded by
    # the test client itself, so it says nothing about the app.)
    "sdks_loaded": sorted(m for m in (
        "openai", "anthropic", "clinicsim.llm.openai_model",
        "clinicsim.llm.openai_compat_model", "clinicsim.llm.anthropic_model",
    ) if m in sys.modules),
}))
"""


def test_no_key_is_read_or_exposed_and_no_model_sdk_is_loaded(db_path: Path) -> None:
    """In a fresh process, as the demo host runs it: API keys are set in the environment
    (as a careless host might), every endpoint is called, and none of them reads a key,
    returns one, or loads a model SDK."""
    env = {
        "PATH": "/usr/bin:/bin",
        "CLINICSIM_READ_ONLY": "1",
        "CLINICSIM_DATABASE_URL": f"sqlite:///{db_path}",
        "GEMINI_API_KEY": "canary-secret",
        "OPENAI_API_KEY": "canary-secret",
        "GROQ_API_KEY": "canary-secret",
        "ANTHROPIC_API_KEY": "canary-secret",
    }
    result = subprocess.run(
        [sys.executable, "-c", SPY], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report == {"canary_leaked": False, "keys_read": [], "sdks_loaded": []}
