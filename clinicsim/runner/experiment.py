"""Run agents x scenarios x k repeats, store every run, evaluate it, and optionally judge it."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from sqlmodel import Session

from clinicsim.agents.registry import AgentSpec
from clinicsim.core.trace import Trace
from clinicsim.eval import EvaluationResult, RubricJudge
from clinicsim.llm import LLMConfigError, RateLimits, infra_error_kind
from clinicsim.llm.budget import Budget, BudgetExceeded
from clinicsim.runner.episode import run_episode
from clinicsim.scenarios.loader import ScenarioBundle
from clinicsim.storage import evaluate_run, load_trace, save_judge_result, save_run


@dataclass(frozen=True)
class RunJob:
    spec: AgentSpec
    bundle: ScenarioBundle
    repeat: int
    seed: int


@dataclass(frozen=True)
class RunOutcome:
    """`trace` is set for every agent outcome (status "completed"), however the run ended."""

    job: RunJob
    agent_id: str
    model_id: str | None
    trace: Trace | None
    status: str = "completed"  # completed | infra_error | incomplete
    error_kind: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class StoredRun:
    run_id: int
    outcome: RunOutcome
    evaluation: EvaluationResult | None
    judge_error: str | None = None


def plan_jobs(
    specs: Sequence[AgentSpec], bundles: Sequence[ScenarioBundle], k: int, base_seed: int = 0
) -> list[RunJob]:
    """Repeat i of every (agent, scenario) uses seed base_seed + i."""
    return [
        RunJob(spec, bundle, repeat=i, seed=base_seed + i)
        for spec in specs
        for bundle in bundles
        for i in range(k)
    ]


def execute(
    job: RunJob, budget: Budget | None = None, limits: RateLimits | None = None
) -> RunOutcome:
    """Run one episode.

    Turn limits, token limits and refusals end the episode normally: they are agent outcomes.
    API errors, timeouts and rate limits (429s still failing after the adapter's retries)
    become infra_error runs. Hitting the spending cap
    makes the run incomplete. Config errors and any other exception (a harness bug) propagate.
    """
    spec = job.spec
    model_id = spec.model.partition("/")[2] if spec.model else None
    if budget is not None and spec.is_llm and budget.exceeded:
        return RunOutcome(job, spec.label, model_id, None, "incomplete", "budget", "not started")
    agent = spec.build(job.bundle, budget=budget, limits=limits)
    try:
        trace = run_episode(agent, job.bundle.scenario, seed=job.seed)
    except BudgetExceeded as exc:
        return RunOutcome(
            job, agent.agent_id, agent.model_id, None, "incomplete", "budget", str(exc)
        )
    except LLMConfigError:
        raise
    except Exception as exc:
        kind = infra_error_kind(exc)
        if kind is None:
            raise
        error = f"{type(exc).__name__}: {exc}"
        return RunOutcome(job, agent.agent_id, agent.model_id, None, "infra_error", kind, error)
    return RunOutcome(job, agent.agent_id, agent.model_id, trace)


def run_jobs(
    session: Session,
    jobs: Sequence[RunJob],
    *,
    experiment_id: int | None = None,
    judge: RubricJudge | None = None,
    workers: int = 1,
    budget: Budget | None = None,
    limits: RateLimits | None = None,
    on_stored: Callable[[StoredRun], None] | None = None,
) -> list[StoredRun]:
    """Execute jobs (concurrently if workers > 1); store and evaluate them on this thread.

    Every job is stored, including those left incomplete once the budget runs out.
    """
    stored: list[StoredRun] = []
    pool = ThreadPoolExecutor(max_workers=max(1, workers))
    try:
        futures = [pool.submit(execute, job, budget, limits) for job in jobs]
        for future in as_completed(futures):
            item = _store(session, future.result(), experiment_id, judge)
            stored.append(item)
            if on_stored:
                on_stored(item)
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown()
    return sorted(stored, key=lambda s: s.run_id)


def _store(
    session: Session, outcome: RunOutcome, experiment_id: int | None, judge: RubricJudge | None
) -> StoredRun:
    job = outcome.job
    run_id = save_run(
        session,
        scenario=job.bundle.scenario,
        agent_id=outcome.agent_id,
        model_id=outcome.model_id,
        trace=outcome.trace,
        seed=job.seed,
        repeat=job.repeat,
        status=outcome.status,
        error_kind=outcome.error_kind,
        error=outcome.error,
        experiment_id=experiment_id,
        reference_steps=len(job.bundle.perfect.steps),
    )
    if outcome.trace is None:
        return StoredRun(run_id, outcome, None)
    # Evaluate the stored copy, so live results and later re-evaluations share one path.
    evaluation = evaluate_run(session, run_id)
    judge_error = None
    if judge is not None and outcome.trace.final_answer:
        try:
            result = judge.judge(job.bundle.scenario, load_trace(session, run_id))
            save_judge_result(session, run_id, result)
        except LLMConfigError:
            raise
        except Exception as exc:  # JudgeError or a provider error: the judge is optional
            judge_error = f"{type(exc).__name__}: {exc}"
    return StoredRun(run_id, outcome, evaluation, judge_error)
