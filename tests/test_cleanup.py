"""Experiments left "running" by a dead process are found by their stopped heartbeat and
marked interrupted; live ones are left alone."""

from __future__ import annotations

import datetime as dt
import time
from pathlib import Path
from typing import Any

import pytest
from sqlmodel import Session
from typer.testing import CliRunner

from clinicsim import cli
from clinicsim.agents import registry
from clinicsim.agents.registry import AgentSpec
from clinicsim.llm import LLMResponse
from clinicsim.runner import experiment as experiment_module
from clinicsim.runner.experiment import plan_jobs, run_jobs
from clinicsim.runner.heartbeat import Heartbeat
from clinicsim.runner.report import load_report_data, render_report
from clinicsim.scenarios import load_all
from clinicsim.storage import (
    create_experiment,
    make_engine,
    mark_stale_experiments,
    stale_experiments,
)
from clinicsim.storage.tables import ExperimentRow
from tests.fakes import FakeChatModel, one_call_per_reply

NOW = dt.datetime(2026, 12, 1, 12, 0, tzinfo=dt.UTC)
EASY = {b.scenario.id: b for b in load_all()}["easy-control"]


@pytest.fixture
def url(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path / 'c.db'}"


def experiment(session: Session, *, beat: dt.datetime | None, status: str = "running") -> int:
    experiment_id = create_experiment(session, name="x", k=1, agents=[], scenario_ids=[])
    row = session.get(ExperimentRow, experiment_id)
    assert row is not None
    row.status = status
    row.heartbeat_at = beat
    row.created_at = NOW - dt.timedelta(days=1)
    session.add(row)
    session.commit()
    return experiment_id


def test_only_running_experiments_with_a_stopped_heartbeat_are_marked(url: str) -> None:
    with Session(make_engine(url)) as session:
        dead = experiment(session, beat=NOW - dt.timedelta(minutes=10))
        never = experiment(session, beat=None)  # from before heartbeats existed
        alive = experiment(session, beat=NOW - dt.timedelta(seconds=40))
        done = experiment(session, beat=NOW - dt.timedelta(days=1), status="completed")
        assert mark_stale_experiments(session, now=NOW) == [dead, never]
        statuses = {
            i: session.get(ExperimentRow, i).status  # type: ignore[union-attr]
            for i in (dead, never, alive, done)
        }
        assert statuses == {
            dead: "interrupted",
            never: "interrupted",
            alive: "running",
            done: "completed",
        }
        assert mark_stale_experiments(session, now=NOW) == []  # idempotent


def test_the_report_explains_a_crash_differently_from_ctrl_c(url: str) -> None:
    with Session(make_engine(url)) as session:
        experiment_id = experiment(session, beat=None)
        mark_stale_experiments(session, now=NOW)
        report = render_report(load_report_data(session, experiment_id))
    [status] = [line for line in report.splitlines() if line.startswith("- Status:")]
    assert "crash or a kill" in status and "Ctrl+C" not in status


def test_a_running_experiment_keeps_beating(url: str) -> None:
    engine = make_engine(url)
    with Session(engine) as session:
        experiment_id = experiment(session, beat=NOW - dt.timedelta(hours=1))
    with Heartbeat(engine, experiment_id, interval_s=0.05):
        time.sleep(0.3)
    with Session(engine) as session:
        assert stale_experiments(session, stale_after_s=60) == []


class SlowModel(FakeChatModel):
    def complete(self, *args: Any) -> LLMResponse:
        time.sleep(0.05)
        return super().complete(*args)


def test_run_jobs_beats_for_its_experiment(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    engine = make_engine(url)
    model = SlowModel(one_call_per_reply(EASY.perfect.calls()), "gemini-3.8-flash")
    monkeypatch.setattr(registry, "make_chat_model", lambda spec, **_: model)
    monkeypatch.setattr(
        experiment_module,
        "Heartbeat",
        lambda engine, experiment_id: Heartbeat(engine, experiment_id, interval_s=0.02),
    )
    with Session(engine) as session:
        experiment_id = experiment(session, beat=NOW - dt.timedelta(hours=1))
        jobs = plan_jobs([AgentSpec("tool_using", "gemini/gemini-3.8-flash", "low")], [EASY], k=1)
        run_jobs(session, jobs, experiment_id=experiment_id)
    with Session(engine) as session:
        row = session.get(ExperimentRow, experiment_id)
        assert row is not None and row.heartbeat_at is not None
        assert row.heartbeat_at.replace(tzinfo=dt.UTC) > NOW


def test_cli_cleanup(url: str) -> None:
    with Session(make_engine(url)) as session:
        stale = experiment(session, beat=None)
    runner = CliRunner()
    result = runner.invoke(cli.app, ["cleanup", "--dry-run", "--db", url])
    assert result.exit_code == 0, result.output
    assert f"experiment {stale}" in result.output and "nothing changed" in result.output
    result = runner.invoke(cli.app, ["cleanup", "--db", url])
    assert result.exit_code == 0 and "Marked 1 abandoned" in result.output
    result = runner.invoke(cli.app, ["cleanup", "--db", url])
    assert "No abandoned experiments." in result.output
