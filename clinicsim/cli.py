"""ClinicSim command-line interface."""

from __future__ import annotations

import datetime as dt
import shlex
import time
from collections import Counter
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
    UserText,
    describe_model,
    make_chat_model,
)
from clinicsim.llm.budget import Budget
from clinicsim.llm.calls import CallContext, ObservedChatModel, call_context
from clinicsim.llm.catalog import model_info
from clinicsim.runner.experiment import (
    DEFAULT_BREAKER_THRESHOLD,
    DEFAULT_RUN_TIMEOUT_SECONDS,
    ResumePlan,
)
from clinicsim.runner.progress import ProgressPrinter
from clinicsim.scenarios.loader import (
    PERTURBED_ROOT,
    SCENARIO_ROOT,
    SCHEMA_PATH,
    ScenarioBundle,
    load_all,
    load_bundle,
    load_variants,
    scenario_dirs,
    scenario_json_schema,
    variant_dirs,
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
        help="Reasoning effort for OpenAI, Gemini and Groq models (required for them; "
        "defaults differ by model). Optional for Ollama, where values are model-defined."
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

QuietOption = Annotated[
    bool,
    typer.Option(
        "--quiet",
        "-q",
        help="Print only one line per finished run, not one per model call, retry and wait.",
    ),
]
RunTimeoutOption = Annotated[
    float,
    typer.Option(
        "--run-timeout",
        min=1,
        help="Wall-clock limit per run in seconds (model calls, retries and --rpm waits). A "
        "run that passes it is recorded as infra_error (timeout). Each HTTP request also "
        "times out after 120 s.",
    ),
]
INTERRUPTED = 130  # exit code after Ctrl+C, as a shell reports SIGINT


@app.callback()
def main() -> None:
    """All data is synthetic and fictional. Not a medical product."""
    # A read-only deployment never calls a model, so it never reads the .env with API keys.
    if not config.read_only():
        config.load_dotenv()


def _engine(db: str | None) -> Engine:
    from clinicsim.storage import make_engine

    return make_engine(db or config.database_url())


def _db_exists(url: str) -> bool:
    """False only for a SQLite file that does not exist yet (other databases are servers)."""
    from sqlalchemy.engine import make_url

    parsed = make_url(url)
    if not parsed.drivername.startswith("sqlite"):
        return True
    database = parsed.database
    return bool(database) and database != ":memory:" and Path(str(database)).exists()


def _split(value: str | None) -> list[str]:
    return [v.strip() for v in (value or "").split(",") if v.strip()]


SCENARIO_HELP = (
    "Scenario ids, comma-separated; 'all' (clean scenarios), 'perturbed' (every variant), or "
    "'paired' (every variant and its clean parent)."
)


def _bundles(scenarios: str) -> list[ScenarioBundle]:
    if scenarios == "all":
        return load_all()
    if scenarios == "perturbed":
        return load_variants()
    if scenarios == "paired":
        variants = load_variants()
        parents = {v.scenario.parent_scenario_id for v in variants}
        clean = {d.name: d for d in scenario_dirs()}
        return [load_bundle(clean[p]) for p in sorted(p for p in parents if p)] + variants
    # Load only the named scenarios: parsing every YAML file is slow as the set grows.
    wanted = _split(scenarios)
    by_id = {d.name: d for d in [*scenario_dirs(), *variant_dirs()]}
    unknown = [s for s in wanted if s not in by_id]
    if unknown:
        raise typer.BadParameter(
            f"unknown scenario(s): {', '.join(unknown)}", param_hint="--scenario"
        )
    return [load_bundle(by_id[s]) for s in wanted]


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
    return LLMRubricJudge(ObservedChatModel(budgeted(model, spec, budget), spec))


@app.command()
def validate(
    root: Annotated[
        Path, typer.Option(help="Directory containing scenario folders.")
    ] = SCENARIO_ROOT,
) -> None:
    """Validate every scenario and its perfect/trap scripts, and the perturbed variants."""
    failures = 0
    dirs = scenario_dirs(root)
    if root == SCENARIO_ROOT:
        dirs += variant_dirs()
    parents = {b.scenario.id: b.scenario for b in load_all(root)}
    for directory in dirs:
        try:
            errors = validate_bundle(load_bundle(directory), parents)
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
def perturb(
    check: Annotated[
        bool, typer.Option(help="Only check that the committed variants are current.")
    ] = False,
) -> None:
    """Regenerate the perturbed variants in data/perturbed/ from the clean scenarios."""
    from clinicsim.scenarios.perturb import build_variants, render_files, write_variants

    variants = build_variants(load_all())
    if check:
        stale = [
            f"{v.id}/{name}"
            for v in variants
            for name, text in render_files(v).items()
            if not (PERTURBED_ROOT / v.id / name).is_file()
            or (PERTURBED_ROOT / v.id / name).read_text(encoding="utf-8") != text
        ]
        extra = sorted({d.name for d in variant_dirs()} - {v.id for v in variants})
        for item in [*stale, *extra]:
            typer.secho(f"out of date: {item}", fg="red")
        if stale or extra:
            typer.echo("run `clinicsim perturb` to regenerate")
            raise typer.Exit(code=1)
        typer.echo(f"{len(variants)} variants current")
        return
    for directory in write_variants(variants):
        typer.echo(f"wrote {directory.relative_to(PERTURBED_ROOT.parent.parent)}")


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
    scenario: Annotated[str, typer.Option(help=SCENARIO_HELP)],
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
    run_timeout: RunTimeoutOption = DEFAULT_RUN_TIMEOUT_SECONDS,
    quiet: QuietOption = False,
    db: DbOption = None,
) -> None:
    """Run one agent on one or more scenarios, k times each, and store the runs.

    Ctrl+C stops making calls, saves the run in progress as incomplete, and exits."""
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
            stored = run_jobs(
                session,
                jobs,
                judge=judge_impl,
                limits=limits,
                on_stored=_echo_run,
                on_event=ProgressPrinter(typer.echo, quiet=quiet),
                run_timeout=run_timeout,
            )
        except LLMConfigError as exc:
            typer.secho(str(exc), fg="red")
            raise typer.Exit(code=2) from exc
        except KeyboardInterrupt:
            typer.secho(
                "Interrupted (Ctrl+C): no further calls were made; the run in progress was "
                "saved as incomplete.",
                fg="yellow",
            )
            raise typer.Exit(code=INTERRUPTED) from None
    passed = sum(1 for s in stored if s.evaluation and s.evaluation.task_success)
    typer.echo(f"{passed}/{len(stored)} runs succeeded")


@app.command()
def experiment(
    ctx: typer.Context,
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
    scenarios: Annotated[str, typer.Option(help=SCENARIO_HELP)] = "all",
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
    fresh: Annotated[
        bool,
        typer.Option(
            "--fresh",
            help="Start a new experiment even if one with the same configuration exists.",
        ),
    ] = False,
    stop_after_outages: Annotated[
        int,
        typer.Option(
            min=1,
            help="Circuit breaker: pause the experiment after this many consecutive runs of "
            "one model fail with a 503. (An exhausted quota stops that model at once.)",
        ),
    ] = DEFAULT_BREAKER_THRESHOLD,
    run_timeout: RunTimeoutOption = DEFAULT_RUN_TIMEOUT_SECONDS,
    quiet: QuietOption = False,
    reports: Annotated[Path | None, typer.Option(help="Report directory.")] = None,
    db: DbOption = None,
) -> None:
    """Run every agent on every scenario k times, then write a markdown report.

    Ctrl+C stops making calls, saves runs in progress as incomplete, writes the report and
    exits; rerun the same command to resume.

    Rerunning the same command resumes the latest experiment with the same configuration
    (agents, models, efforts, scenarios, k, seed, judge, name): completed runs are kept, and
    runs that ended as infra_error or incomplete are retried. --workers, --rpm and
    --max-cost may differ between invocations; the cap applies to each invocation's spend.
    """
    from clinicsim.runner.estimate import describe, estimate, total_cost
    from clinicsim.runner.experiment import (
        CircuitBreaker,
        experiment_key,
        plan_jobs,
        plan_resume,
        run_jobs,
    )
    from clinicsim.storage import (
        create_experiment,
        find_experiment,
        finish_experiment,
        reopen_experiment,
    )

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
    key = experiment_key(
        specs, bundles, k, base_seed=seed, judge=judge, judge_effort=judge_effort, name=name
    )
    url = db or config.database_url()
    previous: int | None = None
    if not fresh and _db_exists(url):  # never create a database just to look
        with Session(_engine(url)) as session:
            _mark_stale(session)
            found = find_experiment(session, key)
            if found is not None:
                assert found.id is not None
                previous = found.id
                plan = plan_resume(session, previous, jobs)
                if not plan.jobs:
                    path = _report_path(previous, reports)
                    if found.status != "completed":
                        finish_experiment(session, previous, str(path))
                        _write_report(session, previous, reports)
                    typer.echo(
                        f"Experiment {previous} already has all {len(jobs)} runs completed; "
                        f"nothing to do. Report: {path}\nPass --fresh to start a new one."
                    )
                    return
                typer.echo(_resume_summary(previous, found.status, plan, len(jobs)))
                jobs = plan.jobs
    remaining = Counter((j.spec.label, j.bundle.scenario.id) for j in jobs)
    estimates = estimate(specs, bundles, k, judge_model=judge, runs=remaining)
    estimated = total_cost(estimates)

    total = len(specs) * len(bundles) * k
    planned = f"{len(specs)} agents x {len(bundles)} scenarios x k={k} = {total} runs"
    typer.echo(planned if previous is None else f"{planned}; {len(jobs)} to run now")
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
    breaker = CircuitBreaker(stop_after_outages)

    settings = {m: describe_model(m, reasoning_effort) for m in model_list}
    if judge:
        settings["judge"] = {"model": judge, **describe_model(judge, judge_effort)}
    for values in settings.values():
        values["requests_per_minute"] = f"at most {rpm} (--rpm)" if rpm else "not limited"
    with Session(_engine(url)) as session:
        try:
            judge_impl = _judge(judge, judge_effort, budget, limits)
        except LLMConfigError as exc:
            typer.secho(str(exc), fg="red")
            raise typer.Exit(code=2) from exc
        if previous is not None:
            experiment_id = previous
            reopen_experiment(session, experiment_id, max_cost_usd=max_cost)
        else:
            experiment_id = create_experiment(
                session,
                name=name or dt.datetime.now(dt.UTC).strftime("baseline-%Y%m%d-%H%M"),
                k=k,
                agents=[s.label for s in specs],
                scenario_ids=[b.scenario.id for b in bundles],
                judge_id=judge_impl.judge_id if judge_impl else None,
                settings=settings,
                max_cost_usd=max_cost,
                config_key=key,
            )
        interrupted = False
        try:
            run_jobs(
                session,
                jobs,
                experiment_id=experiment_id,
                judge=judge_impl,
                workers=workers,
                budget=budget,
                limits=limits,
                breaker=breaker,
                on_stored=_echo_run,
                on_event=ProgressPrinter(typer.echo, quiet=quiet),
                run_timeout=run_timeout,
            )
        except LLMConfigError as exc:
            typer.secho(f"Experiment {experiment_id} stopped: {exc}", fg="red")
            raise typer.Exit(code=2) from exc
        except KeyboardInterrupt:
            interrupted = True
        trip = breaker.tripped
        exhausted = dict(breaker.exhausted)
        stopped = budget is not None and budget.exceeded
        status, reason = "completed", None
        if interrupted:
            status, reason = "interrupted", "stopped by the user (Ctrl+C)"
        elif trip is not None:
            status, reason = "paused", f"circuit breaker: {trip.describe()}"
        elif exhausted:
            status = "paused"
            reason = "; ".join(_quota_stop(m, error) for m, error in exhausted.items())
        elif stopped:
            status = "budget_exceeded"
        # Record the final status first, so the report can say why the experiment stopped.
        path = _report_path(experiment_id, reports)
        finish_experiment(session, experiment_id, str(path), status, reason)
        _write_report(session, experiment_id, reports)
        left = plan_resume(session, experiment_id, plan_jobs(specs, bundles, k, base_seed=seed))
    if interrupted:
        typer.secho(
            f"Experiment {experiment_id} interrupted (Ctrl+C): no further calls were made and "
            f"runs in progress were saved as incomplete. {len(left.jobs)} runs are not "
            "finished; rerun the same command to resume them.",
            fg="yellow",
        )
        typer.echo(f"Report so far: {path}")
        raise typer.Exit(code=INTERRUPTED)
    if trip is not None:
        typer.secho(
            f"Experiment {experiment_id} paused by the circuit breaker: {trip.describe()}\n"
            f"{len(left.jobs)} runs are not finished. Nothing more was sent to any model. "
            "Rerun the same command later to resume: completed runs are kept and only "
            "failed or unstarted runs are retried.",
            fg="red",
        )
        typer.echo(f"Report so far: {path}")
        raise typer.Exit(code=3)
    if exhausted:
        left_by_model = Counter(j.spec.model for j in left.jobs)
        for model, error in exhausted.items():
            typer.secho(
                f"Stopped {model}: 429 with an exhausted quota (e.g. the free tier's daily "
                f"limit). Its {left_by_model[model]} unfinished runs were stopped instead of "
                "failing one by one; other models carried on.",
                fg="red",
            )
            typer.echo(f"  Error: {error or 'no details'}")
        typer.echo(
            f"Experiment {experiment_id} paused with {len(left.jobs)} runs not finished. "
            "Once the quota resets, resume it (completed runs are kept):\n"
            f"  {_resume_command(ctx)}"
        )
        typer.echo(f"Report so far: {path}")
        raise typer.Exit(code=3)
    if stopped:
        assert budget is not None
        typer.secho(
            f"Stopped at the spending cap (${budget.spent:,.2f} of ${budget.max_usd:,.2f}); "
            "unfinished runs are recorded as incomplete. Rerun the same command to retry them.",
            fg="yellow",
        )
    elif left.jobs:
        typer.secho(
            f"{len(left.jobs)} runs ended as infra errors. Rerun the same command to retry "
            "them; completed runs are kept.",
            fg="yellow",
        )
    typer.echo(f"Experiment {experiment_id} done. Report: {path}")


def _quota_stop(model: str, error: str | None) -> str:
    """An experiment's stop reason for a model stopped by an exhausted quota."""
    return (
        f"Stopped {model}: 429 with an exhausted quota (e.g. the free tier's daily limit); "
        f"error: {error or 'no details'}"
    )


def _resume_command(ctx: typer.Context) -> str:
    """The current command with the options given on the command line, minus --fresh, so
    that running it resumes this experiment."""
    words = ["uv", "run", "clinicsim", ctx.info_name or "experiment"]
    for param in ctx.command.params:
        name = param.name
        if name is None or name == "fresh" or not param.opts[0].startswith("--"):
            continue
        source = ctx.get_parameter_source(name)
        if source is None or source.name != "COMMANDLINE":
            continue
        value = ctx.params[name]
        flag = getattr(param, "is_flag", False)
        negative = param.secondary_opts[0] if param.secondary_opts else None
        if flag and value:
            words.append(param.opts[0])
        elif flag and negative:
            words.append(negative)
        elif not flag:
            words += [param.opts[0], str(value)]
    return shlex.join(words)


def _resume_summary(experiment_id: int, status: str, plan: ResumePlan, total: int) -> str:
    retried = sum(plan.retries.values())
    parts = [f"keeping {plan.done} completed"]
    if retried:
        kinds = ", ".join(f"{n} {status}" for status, n in sorted(plan.retries.items()))
        parts.append(f"retrying {retried} ({kinds}; earlier attempts kept as superseded)")
    unstarted = len(plan.jobs) - retried
    if unstarted:
        parts.append(f"starting {unstarted} never run")
    return (
        f"Resuming experiment {experiment_id} (status {status}, same configuration) of "
        f"{total} runs: {'; '.join(parts)}. Pass --fresh to start a new experiment instead."
    )


PING_SYSTEM = "You are a connectivity check. Answer as briefly as possible."
PING_PROMPT = "Reply with the single word: pong"


@app.command()
def ping(
    model: Annotated[str, typer.Option(help="provider/model-id, e.g. gemini/gemini-3.8-flash.")],
    reasoning_effort: Annotated[
        str | None,
        typer.Option(help="Reasoning effort to send. Not sent unless given (provider default)."),
    ] = None,
    timeout: Annotated[
        float, typer.Option(min=1, help="Overall limit in seconds, retries included.")
    ] = 120.0,
) -> None:
    """Make one tiny call and print the reply and latency, or the exact error."""
    from clinicsim.llm import describe_error, infra_error_kind

    if reasoning_effort:
        _check_efforts([model], reasoning_effort, "--reasoning-effort")
    try:
        chat = make_chat_model(model, reasoning_effort=reasoning_effort, require_effort=False)
    except LLMConfigError as exc:
        typer.secho(f"Config error: {exc}", fg="red")
        raise typer.Exit(code=2) from exc
    effort = reasoning_effort or "not sent (provider default)"
    typer.echo(f"Pinging {model} (reasoning effort: {effort}; timeout {timeout:.0f}s)")
    # The reply is printed below; only retries and waits are shown as they happen.
    printer = ProgressPrinter(typer.echo, kinds=frozenset({"retry", "wait"}))
    context = CallContext(
        run="ping",
        model=model,
        deadline=time.monotonic() + timeout,
        limit_s=timeout,
        on_event=printer,
    )
    started = time.monotonic()
    try:
        with call_context(context):
            response = ObservedChatModel(chat, model).complete(
                PING_SYSTEM, [UserText(PING_PROMPT)], []
            )
    except LLMConfigError as exc:
        typer.secho(f"Config error after {time.monotonic() - started:.1f}s: {exc}", fg="red")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        kind = infra_error_kind(exc)
        typer.secho(
            f"FAILED after {time.monotonic() - started:.1f}s"
            + (f" ({kind})" if kind else "")
            + f": {describe_error(exc)}",
            fg="red",
        )
        raise typer.Exit(code=1) from exc
    latency = time.monotonic() - started
    usage = response.usage
    typer.secho(f"Reply: {(response.text or '(empty)')[:500]}", fg="green")
    typer.echo(
        f"Latency: {latency:.2f}s  Tokens: {usage.input_tokens:,} in / "
        f"{usage.output_tokens:,} out  Stop: {response.stop_reason}  "
        f"Calls: {context.calls}"
    )


@app.command()
def reevaluate(
    run_id: Annotated[
        list[int] | None, typer.Option("--run-id", help="Run to re-evaluate (repeatable).")
    ] = None,
    all_runs: Annotated[bool, typer.Option("--all", help="Re-evaluate every stored run.")] = False,
    db: DbOption = None,
) -> None:
    """Re-run the current deterministic evaluator over stored traces. Nothing is re-executed.

    A run whose scenario has since changed only in ground truth is scored against the current
    scenario files; one whose chart changed is scored against what it ran on, and listed as
    needing a rerun."""
    from clinicsim.eval.models import EVALUATOR_VERSION
    from clinicsim.storage import list_runs
    from clinicsim.storage import reevaluate as reevaluate_runs

    if bool(run_id) == all_runs:
        raise typer.BadParameter("pass --run-id (one or more) or --all, not both")
    current = {b.scenario.id: b.scenario for b in [*load_all(), *load_variants()]}
    with Session(_engine(db)) as session:
        ids = run_id or [r.id for r in list_runs(session) if r.id is not None]
        try:
            summary = reevaluate_runs(session, ids, current)
        except KeyError as exc:
            raise typer.BadParameter(str(exc), param_hint="--run-id") from exc
    typer.echo(f"Re-evaluated {summary.evaluated} runs with evaluator v{EVALUATOR_VERSION}.")
    if summary.refreshed:
        typer.echo(
            "Scored against the current ground truth (chart unchanged): "
            f"{', '.join(map(str, summary.refreshed))}"
        )
    if summary.needs_rerun:
        typer.secho(
            "Scenario chart changed since these ran; scored against the version they saw, "
            f"rerun to test the current one: {', '.join(map(str, summary.needs_rerun))}",
            fg="yellow",
        )
    if summary.changed:
        typer.echo(f"task_success changed for runs: {', '.join(map(str, summary.changed))}")
    if summary.skipped:
        typer.echo(
            "Skipped runs that did not complete (never evaluated): "
            f"{', '.join(map(str, summary.skipped))}"
        )


def _mark_stale(session: Session, stale_after_s: float | None = None) -> list[int]:
    from clinicsim.storage import mark_stale_experiments
    from clinicsim.storage.repo import STALE_AFTER_SECONDS

    ids = mark_stale_experiments(session, stale_after_s=stale_after_s or STALE_AFTER_SECONDS)
    if ids:
        typer.secho(
            f"Marked {len(ids)} abandoned experiment(s) as interrupted (no heartbeat): "
            f"{', '.join(map(str, ids))}. Rerun their command to resume.",
            fg="yellow",
        )
    return ids


@app.command()
def cleanup(
    stale_after: Annotated[
        float,
        typer.Option(
            "--stale-after",
            min=1,
            help="Seconds without a heartbeat after which a running experiment counts as "
            "abandoned. Live experiments beat every 30 s.",
        ),
    ] = 300.0,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="List abandoned experiments; change nothing.")
    ] = False,
    db: DbOption = None,
) -> None:
    """Mark experiments left "running" by a crashed or killed process as interrupted.

    Runs automatically when `experiment` starts. Interrupted experiments resume when their
    command is rerun, like after Ctrl+C.
    """
    from clinicsim.storage import stale_experiments

    with Session(_engine(db)) as session:
        if dry_run:
            stale = stale_experiments(session, stale_after_s=stale_after)
            for row in stale:
                typer.echo(f"experiment {row.id} ({row.name}): running, no heartbeat")
            typer.echo(f"{len(stale)} abandoned experiment(s); nothing changed (--dry-run)")
            return
        if not _mark_stale(session, stale_after):
            typer.echo("No abandoned experiments.")


SEED_FILE = Path("data/seed/real-runs.json.gz")


@app.command()
def seed(
    real: Annotated[
        bool,
        typer.Option(help=f"Also import the real free-tier runs in {SEED_FILE}."),
    ] = True,
    force: Annotated[
        bool, typer.Option("--force", help="Seed even if the database already has runs.")
    ] = False,
    db: DbOption = None,
) -> None:
    """Fill a database with demo data for the dashboard. Makes no API call.

    Simulated runs use `demo/...` models through the real agents, environment and
    evaluator; their latency, tokens and prices are simulated and labelled so. Real runs
    are imported from an export of actual experiments.
    """
    from clinicsim.demo.seed import is_seeded
    from clinicsim.demo.seed import seed as run_seed

    with Session(_engine(db)) as session:
        if is_seeded(session) and not force:
            typer.secho("The database already has runs; pass --force to add demo data.", fg="red")
            raise typer.Exit(code=1)
        summary = run_seed(session, real_runs=SEED_FILE if real else None)
    typer.echo(
        f"Seeded {summary.runs} runs ({summary.real_runs} real, "
        f"{summary.runs - summary.real_runs} simulated) in experiments "
        f"{', '.join(map(str, summary.experiments))}."
    )


@app.command("export-seed")
def export_seed(
    experiment_id: Annotated[
        list[int], typer.Option("--experiment-id", help="Experiment to export (repeatable).")
    ],
    out: Annotated[Path, typer.Option(help="Output file.")] = SEED_FILE,
    db: DbOption = None,
) -> None:
    """Export real experiments (current runs, traces, scenario versions) for `seed`."""
    from clinicsim.demo.export import export_runs

    with Session(_engine(db)) as session:
        try:
            n = export_runs(session, experiment_id, out)
        except KeyError as exc:
            raise typer.BadParameter(str(exc), param_hint="--experiment-id") from exc
    typer.echo(f"Exported {n} runs from {len(experiment_id)} experiment(s) to {out}")


DEMO_DATA_DIR = Path("web/public/demo-data")


@app.command("export-static")
def export_static_cmd(
    experiment_id: Annotated[
        list[int], typer.Option("--experiment-id", help="Experiment to export (repeatable).")
    ],
    out: Annotated[
        Path, typer.Option(help="Output directory (replaced). Default: the dashboard's.")
    ] = DEMO_DATA_DIR,
    db: DbOption = None,
) -> None:
    """Export experiments as JSON for the dashboard's static demo (GitHub Pages).

    Writes everything the experiment, run, failure, compare and regression pages need for
    the given experiments into OUT, after checking it holds no secrets and stays small.
    Build the static dashboard with `VITE_DATA_MODE=static npm run build` in web/.
    """
    from clinicsim.demo.static_export import ExportError, export_static

    with Session(_engine(db)) as session:
        try:
            result = export_static(session, experiment_id, out)
        except KeyError as exc:
            raise typer.BadParameter(str(exc), param_hint="--experiment-id") from exc
        except ExportError as exc:
            typer.secho(f"Export refused, nothing written:\n{exc}", fg="red", err=True)
            raise typer.Exit(code=1) from exc
    largest = ", ".join(f"{p} {n / 1024:.0f} KB" for p, n in result.largest)
    typer.echo(
        f"Exported {result.runs} runs from experiment(s) "
        f"{', '.join(map(str, result.experiments))} to {out}: {result.files} files, "
        f"{result.total_bytes / 1024 / 1024:.1f} MB (largest: {largest}). "
        "No secrets found."
    )


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Interface to listen on.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535, help="Port to listen on.")] = 8000,
    static: Annotated[
        Path | None,
        typer.Option(help="Built dashboard to serve at / (web/dist after `npm run build`)."),
    ] = None,
    read_only: Annotated[
        bool,
        typer.Option(
            "--read-only",
            help="Open the database read-only (the database refuses writes), skip migrations "
            "and cleanup, and never read .env. Also set by CLINICSIM_READ_ONLY=1.",
        ),
    ] = False,
    db: DbOption = None,
) -> None:
    """Serve the HTTP API (docs at /docs) and, with --static, the dashboard."""
    import uvicorn

    from clinicsim.api import create_app
    from clinicsim.storage import make_engine

    read_only = read_only or config.read_only()
    url = db or config.database_url()
    if read_only:
        engine = make_engine(url, read_only=True)
    else:
        engine = _engine(url)
        with Session(engine) as session:
            _mark_stale(session)
    if static is not None and not (static / "index.html").is_file():
        raise typer.BadParameter(f"{static}/index.html not found; run `npm run build` in web/")
    mode = " (read-only)" if read_only else ""
    typer.echo(f"ClinicSim on http://{host}:{port}{mode}: API at /api, OpenAPI docs at /docs")
    app_ = create_app(engine, read_only=read_only, static_dir=static)
    uvicorn.run(app_, host=host, port=port, log_level="info")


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
    took = ""
    if o.elapsed_s is not None:
        made = f"{o.calls} calls, " if o.calls is not None else ""
        took = f"  ({made}{o.elapsed_s:.1f}s)"
    if stored.evaluation is None:
        typer.secho(f"{where}  {o.status.upper()} ({o.error_kind}) {o.error}{took}", fg="yellow")
        return
    e = stored.evaluation
    verdict = "pass" if e.task_success else "FAIL"
    end = o.trace.end_reason if o.trace else None
    typer.secho(
        f"{where}  {verdict}  {end}  partial={e.partial_score:.2f}  "
        f"unsafe={e.safety_violation_count}{took}",
        fg="green" if e.task_success else "red",
    )
    if stored.judge_error:
        typer.secho(f"      judge error: {stored.judge_error}", fg="yellow")


if __name__ == "__main__":
    app()
