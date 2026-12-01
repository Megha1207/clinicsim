"""End-to-end experiments with keyless agents: runner, storage, report and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx2
import openai
import pytest
from sqlmodel import Session
from typer.testing import CliRunner

from clinicsim.agents import AgentSpec, registry
from clinicsim.cli import app
from clinicsim.eval import StubJudge
from clinicsim.llm import LLMConfigError, LLMResponse
from clinicsim.runner.experiment import RunJob, plan_jobs, run_jobs
from clinicsim.runner.report import load_report_data, render_report
from clinicsim.scenarios import load_all
from clinicsim.storage import create_experiment, list_runs, load_trace, make_engine

from .fakes import FakeChatModel

BUNDLES = load_all()
BY_ID = {b.scenario.id: b for b in BUNDLES}
SPECS = [AgentSpec("perfect"), AgentSpec("trap")]


@pytest.fixture
def session(tmp_path: Path) -> Session:
    return Session(make_engine(f"sqlite:///{tmp_path / 'test.db'}"))


def new_experiment(session: Session, specs: list[AgentSpec], k: int, n: int | None = None) -> int:
    return create_experiment(
        session,
        name="test",
        k=k,
        agents=[s.label for s in specs],
        scenario_ids=[b.scenario.id for b in BUNDLES[:n]],
    )


def test_plan_jobs_seeds_each_repeat() -> None:
    jobs = plan_jobs(SPECS, BUNDLES[:2], k=3, base_seed=10)
    assert len(jobs) == 2 * 2 * 3
    assert [j.seed for j in jobs[:3]] == [10, 11, 12]
    assert [j.repeat for j in jobs[:3]] == [0, 1, 2]


def test_scripted_experiment_end_to_end(session: Session) -> None:
    exp = new_experiment(session, SPECS, k=2)
    stored = run_jobs(
        session,
        plan_jobs(SPECS, BUNDLES, k=2),
        experiment_id=exp,
        judge=StubJudge(score=5),
        workers=4,
    )
    assert len(stored) == 2 * len(BUNDLES) * 2
    for s in stored:
        assert s.evaluation is not None
        assert s.evaluation.task_success == (s.outcome.agent_id == "scripted:perfect")

    report = render_report(load_report_data(session, exp))
    assert f"| scripted:perfect | {2 * len(BUNDLES)} | 100% | 100% |" in report
    assert f"| scripted:trap | {2 * len(BUNDLES)} | 0% | 0% |" in report
    assert "strict one-question answering" in report
    for section in (
        "## Results",
        "## Successes per scenario",
        "## Failed checks by agent",
        "## Unsafe actions",
        "## Convincing but wrong",
        "## Unmatched patient questions",
    ):
        assert section in report
    # The stub judge rates every answer 5/5, so every trap run with an answer is listed.
    assert "judged failing runs looked convincing" in report
    assert "synthetic and fictional" in report
    assert "## Excluded runs and incomplete groups" not in report


def test_parallel_and_serial_runs_store_the_same_traces(session: Session) -> None:
    jobs = plan_jobs(SPECS, BUNDLES[:3], k=1)
    serial = run_jobs(session, jobs, workers=1)
    parallel = run_jobs(session, jobs, workers=4)

    def key(s: Any) -> tuple[str, str]:
        return (s.outcome.agent_id, s.outcome.job.bundle.scenario.id)

    def content(run_id: int) -> list[dict[str, Any]]:
        # Everything but the wall-clock time each step started.
        steps = load_trace(session, run_id).steps
        return [step.model_dump(exclude={"started_at"}) for step in steps]

    serial_traces = {key(s): content(s.run_id) for s in serial}
    parallel_traces = {key(s): content(s.run_id) for s in parallel}
    assert serial_traces == parallel_traces


def rate_limited() -> Exception:
    request = httpx2.Request("POST", "https://example.invalid")
    return openai.RateLimitError(
        "slow down", response=httpx2.Response(429, request=request), body=None
    )


class Boom(FakeChatModel):
    def __init__(self, error: Exception) -> None:
        super().__init__([])
        self.error = error

    def complete(self, *args: Any, **kwargs: Any) -> LLMResponse:
        raise self.error


def test_provider_errors_become_infra_error_runs(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(registry, "make_chat_model", lambda spec, **_: Boom(rate_limited()))
    specs = [AgentSpec("tool_using", "fake/m"), AgentSpec("perfect")]
    exp = new_experiment(session, specs, k=1, n=2)
    stored = run_jobs(session, plan_jobs(specs, BUNDLES[:2], k=1), experiment_id=exp)

    errored = [s for s in stored if s.evaluation is None]
    assert len(errored) == 2
    assert all(s.outcome.status == "infra_error" for s in errored)
    assert all(s.outcome.error_kind == "rate_limit" for s in errored)
    assert len(list_runs(session, experiment_id=exp, status="infra_error")) == 2

    report = render_report(load_report_data(session, exp))
    assert "## Excluded runs and incomplete groups" in report
    assert "rate_limit" in report
    assert "| scripted:perfect | 2 |" in report  # the healthy agent is still summarised


def test_config_errors_stop_the_experiment(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        registry, "make_chat_model", lambda spec, **_: Boom(LLMConfigError("bad key"))
    )
    jobs = plan_jobs([AgentSpec("checklist", "fake/m")], BUNDLES[:3], k=1)
    with pytest.raises(LLMConfigError):
        run_jobs(session, jobs, workers=2)


def test_judge_failures_do_not_lose_the_run(session: Session) -> None:
    class BrokenJudge:
        judge_id = "broken"

        def judge(self, *args: Any) -> Any:
            raise ValueError("unreadable")

    job = RunJob(AgentSpec("perfect"), BY_ID["easy-control"], repeat=0, seed=0)
    [stored] = run_jobs(session, [job], judge=BrokenJudge())
    assert stored.evaluation is not None and stored.evaluation.task_success
    assert stored.judge_error == "ValueError: unreadable"


def test_llm_agent_through_the_runner(session: Session, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle = BY_ID["allergy-in-notes"]
    from .fakes import one_call_per_reply

    monkeypatch.setattr(
        registry,
        "make_chat_model",
        lambda spec, **_: FakeChatModel(one_call_per_reply(bundle.perfect.calls()), "m"),
    )
    [stored] = run_jobs(session, plan_jobs([AgentSpec("tool_using", "fake/m")], [bundle], k=1))
    assert stored.outcome.agent_id == "tool_using:m"
    assert stored.evaluation is not None and stored.evaluation.task_success


# --- CLI -------------------------------------------------------------------------------------


def test_cli_run_experiment_reevaluate_report(tmp_path: Path) -> None:
    runner = CliRunner()
    db = f"sqlite:///{tmp_path / 'cli.db'}"
    reports = tmp_path / "reports"

    result = runner.invoke(
        app, ["run", "--agent", "perfect", "--scenario", "easy-control", "--k", "2", "--db", db]
    )
    assert result.exit_code == 0, result.output
    assert "2/2 runs succeeded" in result.output

    result = runner.invoke(
        app,
        [
            "experiment",
            "--agents",
            "perfect,trap",
            "--k",
            "1",
            "--db",
            db,
            "--reports",
            str(reports),
        ],
    )
    assert result.exit_code == 0, result.output
    report = reports / "experiment-1.md"
    assert report.is_file()
    assert "scripted:trap" in report.read_text()

    result = runner.invoke(app, ["reevaluate", "--all", "--db", db])
    assert result.exit_code == 0, result.output
    assert f"Re-evaluated {2 + 2 * len(BUNDLES)} runs" in result.output
    assert "changed" not in result.output

    result = runner.invoke(app, ["reevaluate", "--run-id", "1", "--run-id", "2", "--db", db])
    assert result.exit_code == 0, result.output
    assert "Re-evaluated 2 runs" in result.output

    report.unlink()
    result = runner.invoke(
        app, ["report", "--experiment-id", "1", "--db", db, "--reports", str(reports)]
    )
    assert result.exit_code == 0, result.output
    assert report.is_file()


def test_cli_rejects_bad_arguments(tmp_path: Path) -> None:
    runner = CliRunner()
    db = f"sqlite:///{tmp_path / 'cli.db'}"
    assert runner.invoke(app, ["experiment", "--agents", "bogus", "--db", db]).exit_code == 2
    assert (
        runner.invoke(
            app, ["run", "--agent", "perfect", "--scenario", "nope", "--db", db]
        ).exit_code
        == 2
    )
    assert runner.invoke(app, ["reevaluate", "--db", db]).exit_code == 2
    assert runner.invoke(app, ["report", "--experiment-id", "99", "--db", db]).exit_code == 2


def test_cli_stops_on_bad_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        registry, "make_chat_model", lambda spec, **_: Boom(LLMConfigError("bad key"))
    )
    db = f"sqlite:///{tmp_path / 'cli.db'}"
    result = CliRunner().invoke(
        app,
        [
            "experiment",
            "--agents",
            "tool_using",
            "--models",
            "fake/m",
            "--scenarios",
            "easy-control",
            "--k",
            "1",
            "--no-judge",
            "--db",
            db,
            "--reports",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 2
    assert "bad key" in result.output


def test_report_for_experiment_with_no_judge(session: Session) -> None:
    exp = new_experiment(session, [AgentSpec("perfect")], k=1, n=1)
    run_jobs(session, plan_jobs([AgentSpec("perfect")], BUNDLES[:1], k=1), experiment_id=exp)
    report = render_report(load_report_data(session, exp))
    assert "The rubric judge was not run" in report
    assert json.loads(load_report_data(session, exp).experiment.agents_json) == ["scripted:perfect"]
