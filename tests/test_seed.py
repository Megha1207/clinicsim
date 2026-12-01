"""Demo data: simulated runs go through the real agents, environment and evaluator; real
runs round-trip through export and import; everything is deterministic and labelled."""

from __future__ import annotations

import datetime as dt
import random
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session
from typer.testing import CliRunner

from clinicsim import cli
from clinicsim.agents.registry import LLM_AGENTS
from clinicsim.analytics import load_run_facts
from clinicsim.api import create_app
from clinicsim.demo.demo_model import PROFILES, DemoChatModel, plan_calls
from clinicsim.demo.export import REAL_PREFIX, export_runs, import_runs
from clinicsim.demo.seed import EXPERIMENTS, seed
from clinicsim.eval import evaluate
from clinicsim.llm.calls import CallContext, ObservedChatModel, call_context
from clinicsim.runner.episode import run_episode
from clinicsim.scenarios import load_all
from clinicsim.storage import list_runs, llm_calls, load_trace, make_engine
from clinicsim.storage.tables import ExperimentRow

BUNDLES = load_all()
SMALL = [b for b in BUNDLES if b.scenario.id in ("easy-control", "renal-crcl-chain")]
REAL = Path(__file__).parent.parent / "data" / "seed" / "real-runs.json.gz"


def engine(tmp_path: Path, name: str = "s.db"):  # type: ignore[no-untyped-def]
    return make_engine(f"sqlite:///{tmp_path / name}")


@pytest.mark.parametrize("bundle", BUNDLES, ids=[b.scenario.id for b in BUNDLES])
def test_a_demo_model_following_the_perfect_script_passes(bundle: object) -> None:
    """The demo model drives the real LLM agent loop; replaying the perfect script through
    it must pass every scenario, or the simulated data would be meaningless."""
    from clinicsim.scenarios import ScenarioBundle

    assert isinstance(bundle, ScenarioBundle)
    for kind in ("tool_using", "checklist"):
        calls, _ = plan_calls("perfect", bundle.perfect.calls(), bundle.trap.calls())
        model = DemoChatModel(PROFILES["atlas-large"], calls, rng=random.Random(0))
        agent = LLM_AGENTS[kind](ObservedChatModel(model, "demo/atlas-large"))
        with call_context(CallContext(run="t")):
            trace = run_episode(agent, bundle.scenario)
        assert evaluate(bundle.scenario, trace).task_success, (kind, bundle.scenario.id)


def facts_of(path_engine: object) -> list[tuple[object, ...]]:
    with Session(path_engine) as session:  # type: ignore[arg-type]
        return [
            (f.agent_id, f.scenario_id, f.repeat, f.status, f.task_success, f.cost_usd,
             f.latency_s, f.created_at)
            for f in load_run_facts(session)
        ]  # fmt: skip


def test_seeding_is_deterministic(tmp_path: Path) -> None:
    a, b = engine(tmp_path, "a.db"), engine(tmp_path, "b.db")
    for e in (a, b):
        with Session(e) as session:
            seed(session, bundles=SMALL, k=2)
    assert facts_of(a) == facts_of(b)
    assert len(facts_of(a)) == len(EXPERIMENTS) * 4 * len(SMALL) * 2


def test_simulated_runs_are_labelled_and_priced_as_simulated(tmp_path: Path) -> None:
    e = engine(tmp_path)
    with Session(e) as session:
        summary = seed(session, bundles=SMALL, k=2)
        names = [session.get(ExperimentRow, i).name for i in summary.experiments]  # type: ignore[union-attr]
        assert all(n.startswith("[demo] ") for n in names)
        run = next(r for r in list_runs(session) if r.status == "completed")
        assert run.id is not None
        calls = llm_calls(session, run.id)
        assert calls and {c.cost_basis for c in calls} == {"simulated"}
        assert all(c.model.startswith("demo/") for c in calls)
        # Run cost in analytics is the sum of the costs stored at call time.
        [fact] = load_run_facts(session, run_ids=[run.id])
        assert fact.cost_usd == pytest.approx(sum(c.cost_usd or 0 for c in calls))
        # Simulated timings: plausible latencies, steps start when their call did.
        trace = load_trace(session, run.id)
        assert all(c.latency_s >= 0.2 for c in trace.llm_calls)
        assert trace.latency_s > 0.2 * len(trace.llm_calls)
        assert trace.steps[0].started_at == trace.llm_calls[0].started_at
        assert trace.llm_calls[0].started_at.year == 2026
    with TestClient(create_app(e)) as client:
        assert client.get("/api/meta").json()["demo"] is True


def test_a_simulated_timeout_keeps_a_partial_trace(tmp_path: Path) -> None:
    calls, after = plan_calls("timeout", SMALL[0].perfect.calls(), SMALL[0].trap.calls())
    assert after is not None and after < len(calls)
    e = engine(tmp_path)
    with Session(e) as session:
        seed(session, bundles=BUNDLES, k=1, experiments=EXPERIMENTS[:1])
        timeouts = [r for r in list_runs(session) if r.error_kind == "timeout"]
        assert timeouts, "the seed should include at least one simulated timeout"
        run = timeouts[0]
        assert run.id is not None
        trace = load_trace(session, run.id)
        assert trace.steps and trace.llm_calls[-1].error
        assert [f.evaluated for f in load_run_facts(session, run_ids=[run.id])] == [False]


def test_real_runs_round_trip_through_export_and_import(tmp_path: Path) -> None:
    first = engine(tmp_path, "first.db")
    with Session(first) as session:
        imported = import_runs(session, REAL)
        assert imported.runs == 43 and len(imported.experiments) == 3
        names = [session.get(ExperimentRow, i).name for i in imported.experiments]  # type: ignore[union-attr]
        assert all(n.startswith(REAL_PREFIX) for n in names)
        facts = load_run_facts(session)
        assert sum(f.evaluated for f in facts) == 42  # one run was cut off by Ctrl+C
        assert {f.model_spec for f in facts} == {"gemini/gemini-3.5-flash-lite"}
        assert min(f.created_at for f in facts) < dt.datetime(2026, 11, 12, tzinfo=dt.UTC)
        out = tmp_path / "again.json.gz"
        assert export_runs(session, imported.experiments, out) == 43
    second = engine(tmp_path, "second.db")
    with Session(second) as session:
        import_runs(session, out)
    with Session(first) as a, Session(second) as b:
        traces_a = [load_trace(a, r.id) for r in list_runs(a) if r.id]
        traces_b = [load_trace(b, r.id) for r in list_runs(b) if r.id]
        assert traces_a == traces_b


def test_cli_seed_refuses_a_database_with_runs(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'c.db'}"
    with Session(make_engine(url)) as session:
        seed(session, bundles=SMALL, k=1, experiments=EXPERIMENTS[:1])
    result = CliRunner().invoke(cli.app, ["seed", "--no-real", "--db", url])
    assert result.exit_code == 1 and "--force" in result.output
