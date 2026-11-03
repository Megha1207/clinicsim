"""Run agents x scenarios x k repeats, store every run, evaluate it, and optionally judge it.

An experiment is resumable: `plan_resume` keeps its completed runs and plans a retry for
every run that ended as infra_error or incomplete (the old attempt stays in the database,
marked superseded) and for every run never started. A `CircuitBreaker` stops the experiment
when a model keeps failing with outages (503s, exhausted quotas) instead of spending every
remaining run on infra errors.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace

from sqlmodel import Session

from clinicsim.agents.registry import AgentSpec
from clinicsim.core.trace import Trace
from clinicsim.eval import EvaluationResult, RubricJudge
from clinicsim.llm import LLMConfigError, RateLimits, describe_error, infra_error_kind
from clinicsim.llm.budget import Budget, BudgetExceeded
from clinicsim.llm.errors import OUTAGE_KINDS
from clinicsim.runner.episode import run_episode
from clinicsim.scenarios.loader import ScenarioBundle
from clinicsim.storage import (
    evaluate_run,
    list_runs,
    load_trace,
    save_judge_result,
    save_run,
    scenario_version,
)

DEFAULT_BREAKER_THRESHOLD = 3


@dataclass(frozen=True)
class RunJob:
    spec: AgentSpec
    bundle: ScenarioBundle
    repeat: int
    seed: int
    replaces: int | None = None  # the failed run this job retries

    @property
    def slot(self) -> tuple[str, str, int]:
        return (self.spec.label, self.bundle.scenario.id, self.repeat)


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


def experiment_key(
    specs: Sequence[AgentSpec],
    bundles: Sequence[ScenarioBundle],
    k: int,
    *,
    base_seed: int = 0,
    judge: str | None = None,
    judge_effort: str | None = None,
    name: str | None = None,
) -> str:
    """Identifies an experiment's planned runs. Workers, --rpm and --max-cost are left out:
    they change how runs are executed, not which runs they are."""
    config = {
        "agents": [[s.kind, s.model, s.reasoning_effort] for s in specs],
        "scenarios": [[b.scenario.id, scenario_version(b.scenario)] for b in bundles],
        "k": k,
        "seed": base_seed,
        "judge": [judge, judge_effort if judge else None],
        "name": name,
    }
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class ResumePlan:
    jobs: list[RunJob]  # what still has to run, in plan order
    done: int  # completed runs kept as they are
    retries: Counter[str]  # failed runs being retried, by status


def plan_resume(session: Session, experiment_id: int, jobs: Sequence[RunJob]) -> ResumePlan:
    """Keep completed runs; retry infra_error and incomplete runs; start runs never stored."""
    latest = {
        (r.agent_id, r.scenario_id, r.repeat): r
        for r in list_runs(session, experiment_id=experiment_id, current=True)
    }
    todo: list[RunJob] = []
    retries: Counter[str] = Counter()
    done = 0
    for job in jobs:
        previous = latest.get(job.slot)
        if previous is None:
            todo.append(job)
        elif previous.status == "completed":
            done += 1
        else:
            retries[previous.status] += 1
            todo.append(replace(job, replaces=previous.id))
    return ResumePlan(todo, done, retries)


@dataclass(frozen=True)
class Trip:
    model: str  # provider/model-id
    kind: str  # the outage kind of the last failure: unavailable | quota
    count: int
    last_error: str | None

    def describe(self) -> str:
        cause = {
            "unavailable": "503 Service Unavailable (the model is overloaded or down)",
            "quota": "429 with an exhausted quota (e.g. the free tier's daily limit)",
        }.get(self.kind, self.kind)
        return (
            f"{self.model} failed {self.count} runs in a row with {cause}. "
            f"Last error: {self.last_error}"
        )


@dataclass
class CircuitBreaker:
    """Trips when `threshold` consecutive runs of one model end in an outage (a 503 or an
    exhausted quota, after the adapter's own retries). Any other outcome of that model's runs
    resets its count. Thread-safe."""

    threshold: int = DEFAULT_BREAKER_THRESHOLD
    tripped: Trip | None = None
    _streaks: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def record(self, outcome: RunOutcome) -> bool:
        """Count one stored outcome; True if this outcome trips the breaker."""
        model = outcome.job.spec.model
        if model is None or outcome.status == "incomplete":
            return False
        with self._lock:
            if outcome.status == "infra_error" and outcome.error_kind in OUTAGE_KINDS:
                self._streaks[model] = self._streaks.get(model, 0) + 1
            else:
                self._streaks[model] = 0
                return False
            if self.tripped is None and self._streaks[model] >= self.threshold:
                assert outcome.error_kind is not None
                self.tripped = Trip(model, outcome.error_kind, self._streaks[model], outcome.error)
                return True
            return False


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
        return RunOutcome(
            job, agent.agent_id, agent.model_id, None, "infra_error", kind, describe_error(exc)
        )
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
    breaker: CircuitBreaker | None = None,
    on_stored: Callable[[StoredRun], None] | None = None,
) -> list[StoredRun]:
    """Execute jobs (concurrently if workers > 1); store and evaluate them on this thread.

    Every job that starts is stored, including those left incomplete once the budget runs
    out. When the breaker trips, jobs not yet started are skipped and not stored (a resume
    starts them); runs already in flight finish and are stored.
    """

    def work(job: RunJob) -> RunOutcome | None:
        # The breaker is checked and fed on the worker threads, in the order runs finish,
        # so no job starts once it has tripped, however far behind storage is.
        if breaker is not None and breaker.tripped is not None:
            return None
        outcome = execute(job, budget, limits)
        if breaker is not None:
            breaker.record(outcome)
        return outcome

    stored: list[StoredRun] = []
    pool = ThreadPoolExecutor(max_workers=max(1, workers))
    try:
        futures = [pool.submit(work, job) for job in jobs]
        for future in as_completed(futures):
            outcome = future.result()
            if outcome is None:  # skipped: the breaker had tripped
                continue
            item = _store(session, outcome, experiment_id, judge)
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
        agent_id=job.spec.label,  # the slot a resume matches runs on
        model_id=outcome.model_id,
        trace=outcome.trace,
        seed=job.seed,
        repeat=job.repeat,
        status=outcome.status,
        error_kind=outcome.error_kind,
        error=outcome.error,
        experiment_id=experiment_id,
        reference_steps=len(job.bundle.perfect.steps),
        supersedes=job.replaces,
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
            judge_error = describe_error(exc)
    return StoredRun(run_id, outcome, evaluation, judge_error)
