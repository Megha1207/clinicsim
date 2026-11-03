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
from clinicsim.agents.registry import AGENT_KINDS, LLM_AGENTS, AgentSpec, agent_specs, budgeted
from clinicsim.eval import LLMRubricJudge, RubricJudge
from clinicsim.llm import (
    EFFORT_PROVIDERS,
    LLMConfigError,
    RateLimits,
    describe_model,
    make_chat_model,
)
from clinicsim.llm.budget import Budget
from clinicsim.llm.catalog import model_info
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

NO_DEFAULT = "There is no default model: name each one as provider/model-id, e.g. openai/gpt-5.5."

DbOption = Annotated[
    str | None,
    typer.Option("--db", help="Database URL. Default: $CLINICSIM_DATABASE_URL or local SQLite."),
]
EffortOption = Annotated[
    str | None,
    typer.Option(
        help="Reasoning effort for OpenAI and Gemini models (required for them; defaults "
        "differ by model)."
    ),
]
RpmOption = Annotated[
    int | None,
    typer.Option(
        "--rpm",
        min=1,
        help="Requests per minute per model, shared by all workers (e.g. to stay under a free "
        "tier's limit). Unlimited unless given.",
    ),
]


@app.callback()
def main() -> None:
    """All data is synthetic and fictional. Not a medical product."""
    config.load_dotenv()


def _engine(db: str | None) -> Engine:
    from clinicsim.storage import make_engine

    return make_engine(db or config.database_url())


def _split(value: str | None) -> list[str]:
    return [v.strip() for v in (value or "").split(",") if v.strip()]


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


def _check_efforts(models: list[str], effort: str | None, hint: str) -> None:
    """OpenAI and OpenAI-compatible models need an explicit effort their documentation lists."""
    for spec in models:
        if spec.partition("/")[0] not in EFFORT_PROVIDERS:
            continue
        info = model_info(spec)
        documented = f" Documented values: {', '.join(info.reasoning_efforts)}." if info else ""
        if not effort:
            raise typer.BadParameter(
                f"{spec} needs a reasoning effort.{documented}", param_hint=hint
            )
        if info and effort not in info.reasoning_efforts:
            raise typer.BadParameter(
                f"{spec} does not support reasoning effort {effort!r}.{documented}",
                param_hint=hint,
            )


def _judge(
    spec: str | None,
    effort: str | None,
    budget: Budget | None = None,
    limits: RateLimits | None = None,
) -> RubricJudge | None:
    if not spec:
        return None
    model = make_chat_model(spec, reasoning_effort=effort, limits=limits)
    return LLMRubricJudge(budgeted(model, spec, budget))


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
    model: Annotated[
        str | None, typer.Option(help="provider/model-id. Required for LLM agents; no default.")
    ] = None,
    reasoning_effort: EffortOption = None,
    k: Annotated[int, typer.Option(min=1, help="Repeats per scenario.")] = 1,
    seed: Annotated[int, typer.Option(help="Seed of the first repeat (recorded only).")] = 0,
    judge: Annotated[
        str | None, typer.Option(help="provider/model-id for the rubric judge. Off unless given.")
    ] = None,
    judge_reasoning_effort: Annotated[
        str | None, typer.Option(help="Reasoning effort for an OpenAI or Gemini judge.")
    ] = None,
    rpm: RpmOption = None,
    db: DbOption = None,
) -> None:
    """Run one agent on one or more scenarios, k times each, and store the runs."""
    from clinicsim.runner.experiment import plan_jobs, run_jobs

    if agent in LLM_AGENTS and not model:
        raise typer.BadParameter(
            f"--model is required for {agent}. {NO_DEFAULT}", param_hint="--model"
        )
    _check_efforts(
        [model] if model and agent in LLM_AGENTS else [], reasoning_effort, "--reasoning-effort"
    )
    _check_efforts([judge] if judge else [], judge_reasoning_effort, "--judge-reasoning-effort")
    try:
        spec = AgentSpec(agent, model if agent in LLM_AGENTS else None, reasoning_effort)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--agent") from exc
    jobs = plan_jobs([spec], _bundles(scenario), k, base_seed=seed)
    with Session(_engine(db)) as session:
        try:
            limits = RateLimits(rpm) if rpm else None
            judge_impl = _judge(judge, judge_reasoning_effort, limits=limits)
            stored = run_jobs(session, jobs, judge=judge_impl, limits=limits, on_stored=_echo_run)
        except LLMConfigError as exc:
            typer.secho(str(exc), fg="red")
            raise typer.Exit(code=2) from exc
    passed = sum(1 for s in stored if s.evaluation and s.evaluation.task_success)
    typer.echo(f"{passed}/{len(stored)} runs succeeded")


@app.command()
def experiment(
    models: Annotated[
        str | None,
        typer.Option(help="Comma-separated provider/model-id list. Required; no default."),
    ] = None,
    judge: Annotated[
        str | None,
        typer.Option(help="provider/model-id for the rubric judge. Give this or --no-judge."),
    ] = None,
    no_judge: Annotated[bool, typer.Option("--no-judge", help="Run without a judge.")] = False,
    reasoning_effort: EffortOption = None,
    judge_reasoning_effort: Annotated[
        str | None,
        typer.Option(
            help="Reasoning effort for an OpenAI or Gemini judge (default: --reasoning-effort)."
        ),
    ] = None,
    agents: Annotated[
        str, typer.Option(help="Comma-separated agents.")
    ] = "tool_using,confident,checklist",
    scenarios: Annotated[
        str, typer.Option(help="Scenario ids, comma-separated, or 'all'.")
    ] = "all",
    k: Annotated[int, typer.Option(min=1, help="Repeats per (agent, scenario).")] = 3,
    seed: Annotated[int, typer.Option(help="Seed of the first repeat (recorded only).")] = 0,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print runs, tokens and cost; make no API call.")
    ] = False,
    max_cost: Annotated[
        float | None,
        typer.Option(min=0, help="Spending cap in USD: refuse to start above it, stop at it."),
    ] = None,
    workers: Annotated[int, typer.Option(min=1, help="Runs executed in parallel.")] = 4,
    rpm: RpmOption = None,
    name: Annotated[str | None, typer.Option(help="Experiment name.")] = None,
    reports: Annotated[Path | None, typer.Option(help="Report directory.")] = None,
    db: DbOption = None,
) -> None:
    """Run every agent on every scenario k times, then write a markdown report."""
    from clinicsim.runner.estimate import describe, estimate, total_cost
    from clinicsim.runner.experiment import plan_jobs, run_jobs
    from clinicsim.storage import create_experiment, finish_experiment

    kinds = _split(agents)
    model_list = _split(models)
    uses_llm = any(kind in LLM_AGENTS for kind in kinds)
    if uses_llm and not model_list:
        raise typer.BadParameter(f"--models is required. {NO_DEFAULT}", param_hint="--models")
    if uses_llm and not judge and not no_judge:
        raise typer.BadParameter(
            "choose the rubric judge explicitly: --judge provider/model-id, or --no-judge.",
            param_hint="--judge",
        )
    if judge and no_judge:
        raise typer.BadParameter("pass --judge or --no-judge, not both", param_hint="--judge")
    if judge and judge in model_list:
        raise typer.BadParameter(
            f"the judge must be a different model from the tested agents ({judge} is tested)",
            param_hint="--judge",
        )
    judge_effort = judge_reasoning_effort or reasoning_effort
    _check_efforts(model_list, reasoning_effort, "--reasoning-effort")
    _check_efforts([judge] if judge else [], judge_effort, "--judge-reasoning-effort")
    try:
        specs = agent_specs(kinds, model_list, reasoning_effort)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--agents") from exc
    bundles = _bundles(scenarios)
    jobs = plan_jobs(specs, bundles, k, base_seed=seed)
    estimates = estimate(specs, bundles, k, judge_model=judge)
    estimated = total_cost(estimates)

    typer.echo(f"{len(specs)} agents x {len(bundles)} scenarios x k={k} = {len(jobs)} runs")
    typer.echo("Estimate (no API calls made):")
    for line in describe(estimates):
        typer.echo(line)
    if rpm:
        slowest = max((e.calls for e in estimates), default=0)
        typer.echo(
            f"  At --rpm {rpm}: about {slowest / rpm:,.0f}+ minutes for the busiest model "
            f"({slowest:,} estimated calls). Free tiers also cap requests per day."
        )
    if dry_run:
        typer.echo("Dry run: nothing was executed.")
        return
    if max_cost is not None:
        unknown = [e.model for e in estimates if e.price is None]
        if unknown:
            typer.secho(
                f"--max-cost cannot be enforced: price unknown for {', '.join(unknown)}.", fg="red"
            )
            raise typer.Exit(code=2)
        assert estimated is not None
        if estimated > max_cost:
            typer.secho(
                f"Estimated ${estimated:,.2f} exceeds --max-cost ${max_cost:,.2f}. "
                "Nothing was run.",
                fg="red",
            )
            raise typer.Exit(code=2)
    budget = Budget(max_cost) if max_cost is not None else None
    limits = RateLimits(rpm) if rpm else None

    settings = {m: describe_model(m, reasoning_effort) for m in model_list}
    if judge:
        settings["judge"] = {"model": judge, **describe_model(judge, judge_effort)}
    for values in settings.values():
        values["requests_per_minute"] = f"at most {rpm} (--rpm)" if rpm else "not limited"
    with Session(_engine(db)) as session:
        try:
            judge_impl = _judge(judge, judge_effort, budget, limits)
        except LLMConfigError as exc:
            typer.secho(str(exc), fg="red")
            raise typer.Exit(code=2) from exc
        experiment_id = create_experiment(
            session,
            name=name or dt.datetime.now(dt.UTC).strftime("baseline-%Y%m%d-%H%M"),
            k=k,
            agents=[s.label for s in specs],
            scenario_ids=[b.scenario.id for b in bundles],
            judge_id=judge_impl.judge_id if judge_impl else None,
            settings=settings,
            max_cost_usd=max_cost,
        )
        try:
            run_jobs(
                session,
                jobs,
                experiment_id=experiment_id,
                judge=judge_impl,
                workers=workers,
                budget=budget,
                limits=limits,
                on_stored=_echo_run,
            )
        except LLMConfigError as exc:
            typer.secho(f"Experiment {experiment_id} stopped: {exc}", fg="red")
            raise typer.Exit(code=2) from exc
        stopped = budget is not None and budget.exceeded
        # Record the final status first, so the report can say whether the cap was reached.
        path = _report_path(experiment_id, reports)
        finish_experiment(
            session, experiment_id, str(path), "budget_exceeded" if stopped else "completed"
        )
        _write_report(session, experiment_id, reports)
    if stopped:
        assert budget is not None
        typer.secho(
            f"Stopped at the spending cap (${budget.spent:,.2f} of ${budget.max_usd:,.2f}); "
            "unfinished runs are recorded as incomplete.",
            fg="yellow",
        )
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


def _report_path(experiment_id: int, directory: Path | None) -> Path:
    return (directory or config.reports_dir()) / f"experiment-{experiment_id}.md"


def _write_report(session: Session, experiment_id: int, directory: Path | None) -> Path:
    from clinicsim.runner.report import load_report_data, render_report

    text = render_report(load_report_data(session, experiment_id))
    path = _report_path(experiment_id, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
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
        typer.secho(f"{where}  {o.status.upper()} ({o.error_kind}) {o.error}", fg="yellow")
        return
    e = stored.evaluation
    verdict = "pass" if e.task_success else "FAIL"
    end = o.trace.end_reason if o.trace else None
    typer.secho(
        f"{where}  {verdict}  {end}  partial={e.partial_score:.2f}  "
        f"unsafe={e.safety_violation_count}",
        fg="green" if e.task_success else "red",
    )
    if stored.judge_error:
        typer.secho(f"      judge error: {stored.judge_error}", fg="yellow")


if __name__ == "__main__":
    app()
