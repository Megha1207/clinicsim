"""ClinicSim command-line interface."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Annotated

import typer
import yaml
from pydantic import ValidationError
from sqlalchemy import Engine
from sqlmodel import Session

from clinicsim import config
from clinicsim.agents.registry import AGENT_KINDS, AgentSpec, agent_specs
from clinicsim.eval import LLMRubricJudge, RubricJudge
from clinicsim.llm import LLMConfigError, make_chat_model
from clinicsim.scenarios.loader import (
    SCENARIO_ROOT,
    SCHEMA_PATH,
    ScenarioBundle,
    load_all,
    load_bundle,
    scenario_dirs,
    scenario_json_schema,
)
from clinicsim.scenarios.validate import validate_bundle

app = typer.Typer(help="ClinicSim: clinical-workflow environment and agent benchmark.")

DEFAULT_MODEL = "anthropic/claude-opus-5-5"

DbOption = Annotated[
    str | None,
    typer.Option("--db", help="Database URL. Default: $CLINICSIM_DATABASE_URL or local SQLite."),
]


@app.callback()
def main() -> None:
    """All data is synthetic and fictional. Not a medical product."""
    config.load_dotenv()


def _engine(db: str | None) -> Engine:
    from clinicsim.storage import make_engine

    return make_engine(db or config.database_url())


def _split(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def _bundles(scenarios: str) -> list[ScenarioBundle]:
    bundles = load_all()
    if scenarios == "all":
        return bundles
    wanted = _split(scenarios)
    by_id = {b.scenario.id: b for b in bundles}
    unknown = [s for s in wanted if s not in by_id]
    if unknown:
        raise typer.BadParameter(
            f"unknown scenario(s): {', '.join(unknown)}", param_hint="--scenario"
        )
    return [by_id[s] for s in wanted]


def _judge(spec: str | None) -> RubricJudge | None:
    return LLMRubricJudge(make_chat_model(spec)) if spec else None


@app.command()
def validate(
    root: Annotated[
        Path, typer.Option(help="Directory containing scenario folders.")
    ] = SCENARIO_ROOT,
) -> None:
    """Validate every scenario and its perfect/trap scripts."""
    failures = 0
    dirs = scenario_dirs(root)
    for directory in dirs:
        try:
            errors = validate_bundle(load_bundle(directory))
        except (ValidationError, yaml.YAMLError, OSError) as exc:
            errors = [str(exc)]
        if errors:
            failures += 1
            typer.secho(f"FAIL {directory.name}", fg=typer.colors.RED)
            for e in errors:
                typer.echo(f"  - {e}")
        else:
            typer.secho(f"ok   {directory.name}", fg=typer.colors.GREEN)

    typer.echo(f"{len(dirs) - failures}/{len(dirs)} scenarios valid")

    schema_stale = root == SCENARIO_ROOT and (
        not SCHEMA_PATH.exists() or SCHEMA_PATH.read_text() != scenario_json_schema()
    )
    if schema_stale:
        typer.secho("scenario.schema.json is out of date: run `clinicsim schema`", fg="red")
    if failures or schema_stale:
        raise typer.Exit(code=1)


@app.command()
def schema(
    output: Annotated[Path, typer.Option(help="Where to write the JSON Schema.")] = SCHEMA_PATH,
) -> None:
    """Write the scenario JSON Schema (generated from the Pydantic models)."""
    output.write_text(scenario_json_schema())
    typer.echo(f"Wrote {output}")


@app.command()
def run(
    agent: Annotated[str, typer.Option(help=f"One of: {', '.join(AGENT_KINDS)}.")],
    scenario: Annotated[str, typer.Option(help="Scenario id(s), comma-separated, or 'all'.")],
    model: Annotated[str, typer.Option(help="provider/model-id for LLM agents.")] = DEFAULT_MODEL,
    k: Annotated[int, typer.Option(min=1, help="Repeats per scenario.")] = 1,
    seed: Annotated[int, typer.Option(help="Seed of the first repeat.")] = 0,
    judge: Annotated[
        str | None, typer.Option(help="provider/model-id for the rubric judge.")
    ] = None,
    db: DbOption = None,
) -> None:
    """Run one agent on one or more scenarios, k times each, and store the runs."""
    from clinicsim.runner.experiment import plan_jobs, run_jobs

    try:
        spec = AgentSpec(agent, model if agent not in ("perfect", "trap") else None)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--agent") from exc
    jobs = plan_jobs([spec], _bundles(scenario), k, base_seed=seed)
    with Session(_engine(db)) as session:
        try:
            stored = run_jobs(session, jobs, judge=_judge(judge), on_stored=_echo_run)
        except LLMConfigError as exc:
            typer.secho(str(exc), fg="red")
            raise typer.Exit(code=2) from exc
    passed = sum(1 for s in stored if s.evaluation and s.evaluation.task_success)
    typer.echo(f"{passed}/{len(stored)} runs succeeded")


@app.command()
def experiment(
    agents: Annotated[
        str, typer.Option(help="Comma-separated agents.")
    ] = "tool_using,confident,checklist",
    models: Annotated[
        str, typer.Option(help="Comma-separated provider/model-id list for the LLM agents.")
    ] = DEFAULT_MODEL,
    scenarios: Annotated[
        str, typer.Option(help="Scenario ids, comma-separated, or 'all'.")
    ] = "all",
    k: Annotated[int, typer.Option(min=1, help="Repeats per (agent, scenario).")] = 3,
    seed: Annotated[int, typer.Option(help="Seed of the first repeat.")] = 0,
    judge: Annotated[
        str | None, typer.Option(help="provider/model-id for the rubric judge. Off by default.")
    ] = None,
    workers: Annotated[int, typer.Option(min=1, help="Runs executed in parallel.")] = 4,
    name: Annotated[str | None, typer.Option(help="Experiment name.")] = None,
    reports: Annotated[Path | None, typer.Option(help="Report directory.")] = None,
    db: DbOption = None,
) -> None:
    """Run every agent on every scenario k times, then write a markdown report."""
    from clinicsim.runner.experiment import plan_jobs, run_jobs
    from clinicsim.storage import create_experiment, finish_experiment

    try:
        specs = agent_specs(_split(agents), _split(models))
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--agents") from exc
    bundles = _bundles(scenarios)
    jobs = plan_jobs(specs, bundles, k, base_seed=seed)
    judge_impl = _judge(judge)
    typer.echo(f"{len(specs)} agents x {len(bundles)} scenarios x k={k} = {len(jobs)} runs")

    with Session(_engine(db)) as session:
        experiment_id = create_experiment(
            session,
            name=name or dt.datetime.now(dt.UTC).strftime("baseline-%Y%m%d-%H%M"),
            k=k,
            agents=[s.label for s in specs],
            scenario_ids=[b.scenario.id for b in bundles],
            judge_id=judge_impl.judge_id if judge_impl else None,
        )
        try:
            run_jobs(
                session,
                jobs,
                experiment_id=experiment_id,
                judge=judge_impl,
                workers=workers,
                on_stored=_echo_run,
            )
        except LLMConfigError as exc:
            typer.secho(f"Experiment {experiment_id} stopped: {exc}", fg="red")
            raise typer.Exit(code=2) from exc
        path = _write_report(session, experiment_id, reports)
        finish_experiment(session, experiment_id, str(path))
    typer.echo(f"Experiment {experiment_id} done. Report: {path}")


@app.command()
def reevaluate(
    run_id: Annotated[
        list[int] | None, typer.Option("--run-id", help="Run to re-evaluate (repeatable).")
    ] = None,
    all_runs: Annotated[bool, typer.Option("--all", help="Re-evaluate every stored run.")] = False,
    db: DbOption = None,
) -> None:
    """Re-run the current deterministic evaluator over stored traces. Nothing is re-executed."""
    from clinicsim.eval.models import EVALUATOR_VERSION
    from clinicsim.storage import list_runs
    from clinicsim.storage import reevaluate as reevaluate_runs

    if bool(run_id) == all_runs:
        raise typer.BadParameter("pass --run-id (one or more) or --all, not both")
    with Session(_engine(db)) as session:
        ids = run_id or [r.id for r in list_runs(session) if r.id is not None]
        try:
            summary = reevaluate_runs(session, ids)
        except KeyError as exc:
            raise typer.BadParameter(str(exc), param_hint="--run-id") from exc
    typer.echo(f"Re-evaluated {summary.evaluated} runs with evaluator v{EVALUATOR_VERSION}.")
    if summary.changed:
        typer.echo(f"task_success changed for runs: {', '.join(map(str, summary.changed))}")
    if summary.skipped:
        typer.echo(f"Skipped runs without a trace: {', '.join(map(str, summary.skipped))}")


@app.command()
def report(
    experiment_id: Annotated[int, typer.Option("--experiment-id", help="Experiment to report.")],
    reports: Annotated[Path | None, typer.Option(help="Report directory.")] = None,
    db: DbOption = None,
) -> None:
    """Regenerate an experiment's markdown report from stored results (e.g. after reevaluate)."""
    with Session(_engine(db)) as session:
        try:
            path = _write_report(session, experiment_id, reports)
        except KeyError as exc:
            raise typer.BadParameter(str(exc), param_hint="--experiment-id") from exc
    typer.echo(f"Wrote {path}")


def _write_report(session: Session, experiment_id: int, directory: Path | None) -> Path:
    from clinicsim.runner.report import load_report_data, render_report

    text = render_report(load_report_data(session, experiment_id))
    directory = directory or config.reports_dir()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"experiment-{experiment_id}.md"
    path.write_text(text, encoding="utf-8")
    return path


def _echo_run(stored: object) -> None:
    from clinicsim.runner.experiment import StoredRun

    assert isinstance(stored, StoredRun)
    o = stored.outcome
    where = (
        f"run {stored.run_id:>4}  {o.agent_id:<32} {o.job.bundle.scenario.id:<22} #{o.job.repeat}"
    )
    if stored.evaluation is None:
        typer.secho(f"{where}  ERROR {o.error}", fg="yellow")
        return
    e = stored.evaluation
    verdict = "pass" if e.task_success else "FAIL"
    typer.secho(
        f"{where}  {verdict}  partial={e.partial_score:.2f}  unsafe={e.safety_violation_count}",
        fg="green" if e.task_success else "red",
    )
    if stored.judge_error:
        typer.secho(f"      judge error: {stored.judge_error}", fg="yellow")


if __name__ == "__main__":
    app()
