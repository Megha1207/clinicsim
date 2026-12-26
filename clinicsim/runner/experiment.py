"""Run agents x scenarios x k repeats, store every run, evaluate it, and optionally judge it.

An experiment is resumable: `plan_resume` keeps its completed runs and plans a retry for
every run that ended as infra_error or incomplete (the old attempt stays in the database,
marked superseded) and for every run never started. A `CircuitBreaker` stops the experiment
when a model keeps failing with 503s, and stops one model's remaining runs as soon as one ends
on an exhausted quota (e.g. the free tier's daily limit), instead of spending every remaining
run on infra errors.
"""

from __future__ import annotations

import hashlib
import json
import queue
import signal
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace

from sqlalchemy import Engine
from sqlmodel import Session

from clinicsim.agents.registry import AgentSpec
from clinicsim.core.trace import Trace
from clinicsim.eval import EvaluationResult, RubricJudge
from clinicsim.llm import LLMConfigError, RateLimits, describe_error, infra_error_kind
from clinicsim.llm.budget import Budget, BudgetExceeded
from clinicsim.llm.calls import CallContext, EventSink, RunCancelled, call_context
from clinicsim.runner.episode import EpisodeRecorder, run_episode
from clinicsim.runner.heartbeat import Heartbeat
from clinicsim.scenarios.loader import ScenarioBundle
from clinicsim.storage import (
    evaluate_run,
    list_runs,
    load_trace,
    save_judge_result,
    save_llm_calls,
    save_run,
    scenario_version,
)

DEFAULT_BREAKER_THRESHOLD = 3
# Wall-clock limit per run (all its model calls, retries and --rpm waits). Generous: at
# --rpm 5 a 25-call run spends 5 minutes just being paced.
DEFAULT_RUN_TIMEOUT_SECONDS = 900.0
# How long past its deadline a run may go before the watchdog abandons it. Adapters stop at
# the deadline on their own; this catches a call that ignores its timeout.
WATCHDOG_GRACE_SECONDS = 30.0
WATCHDOG_POLL_SECONDS = 0.5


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
    """`trace` is set for every agent outcome (status "completed"), however the run ended,
    and is a partial trace (the steps and model calls so far) for a run that started but did
    not finish (infra_error, incomplete). Only completed runs are evaluated."""

    job: RunJob
    agent_id: str
    model_id: str | None
    trace: Trace | None
    status: str = "completed"  # completed | infra_error | incomplete
    error_kind: str | None = None
    error: str | None = None
    elapsed_s: float | None = None  # wall-clock time of the run
    calls: int | None = None  # model calls made; None when the runner decided the outcome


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
    kind: str  # the outage kind of the last failure: unavailable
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
    """Trips when `threshold` consecutive runs of one model end in a 503 (after the
    adapter's own retries); any other outcome of that model's runs resets its count.

    A run that ends on an exhausted quota (the free tier's daily limit, no credits) stops
    only its model: that model's runs not yet started are skipped (`skips`), and the other
    models carry on. Thread-safe."""

    threshold: int = DEFAULT_BREAKER_THRESHOLD
    tripped: Trip | None = None
    # Models stopped by an exhausted quota, with the error of the run that hit it.
    exhausted: dict[str, str | None] = field(default_factory=dict)
    _streaks: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def skips(self, job: RunJob) -> bool:
        """True if `job` should not start: its model's quota is exhausted."""
        with self._lock:
            return job.spec.model is not None and job.spec.model in self.exhausted

    def record(self, outcome: RunOutcome) -> bool:
        """Count one stored outcome; True if this outcome trips the breaker."""
        model = outcome.job.spec.model
        if model is None or outcome.status == "incomplete":
            return False
        with self._lock:
            if outcome.status == "infra_error" and outcome.error_kind == "quota":
                self.exhausted.setdefault(model, outcome.error)
                return False
            if outcome.status == "infra_error" and outcome.error_kind == "unavailable":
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
    job: RunJob,
    budget: Budget | None = None,
    limits: RateLimits | None = None,
    *,
    run_timeout: float | None = None,
    stop: threading.Event | None = None,
    on_event: EventSink | None = None,
    label: str | None = None,
    recorder: EpisodeRecorder | None = None,
) -> RunOutcome:
    """Run one episode.

    Turn limits, token limits and refusals end the episode normally: they are agent outcomes.
    API errors, timeouts, rate limits (429s still failing after the adapter's retries) and
    passing the `run_timeout` wall-clock limit become infra_error runs. Hitting the spending
    cap, or a stop request (Ctrl+C), makes the run incomplete. Config errors and any other
    exception (a harness bug) propagate.

    The episode is recorded into `recorder` as it runs (a fresh one if not given), so runs
    that do not finish keep a partial trace, and the caller can snapshot a stuck run.
    """
    spec = job.spec
    model_id = spec.model.partition("/")[2] if spec.model else None
    if budget is not None and spec.is_llm and budget.exceeded:
        return RunOutcome(job, spec.label, model_id, None, "incomplete", "budget", "not started")
    started = time.monotonic()
    context = CallContext(
        run=label or _run_label(job),
        model=spec.model,
        deadline=started + run_timeout if run_timeout is not None else None,
        limit_s=run_timeout,
        stop=stop,
        on_event=on_event,
    )
    with call_context(context):
        context.emit("start")
        outcome = _execute(job, budget, limits, recorder or EpisodeRecorder())
    return replace(outcome, elapsed_s=time.monotonic() - started, calls=context.calls)


def _execute(
    job: RunJob, budget: Budget | None, limits: RateLimits | None, recorder: EpisodeRecorder
) -> RunOutcome:
    agent = job.spec.build(job.bundle, budget=budget, limits=limits)
    try:
        trace = run_episode(agent, job.bundle.scenario, seed=job.seed, recorder=recorder)
    except BudgetExceeded as exc:
        return RunOutcome(
            job, agent.agent_id, agent.model_id, recorder.partial(), "incomplete", "budget",
            str(exc),
        )  # fmt: skip
    except RunCancelled as exc:
        return RunOutcome(
            job, agent.agent_id, agent.model_id, recorder.partial(), "incomplete", "interrupted",
            str(exc),
        )  # fmt: skip
    except LLMConfigError:
        raise
    except Exception as exc:
        kind = infra_error_kind(exc)
        if kind is None:
            raise
        return RunOutcome(
            job, agent.agent_id, agent.model_id, recorder.partial(), "infra_error", kind,
            describe_error(exc),
        )  # fmt: skip
    return RunOutcome(job, agent.agent_id, agent.model_id, trace)


def _run_label(job: RunJob, position: str | None = None) -> str:
    where = f"{job.spec.label} {job.bundle.scenario.id} #{job.repeat}"
    return f"run {position} {where}" if position else f"run {where}"


def _runner_outcome(
    item: _Running, status: str, kind: str, error: str, elapsed: float
) -> RunOutcome:
    """An outcome decided by the runner itself (watchdog or Ctrl+C), not by the run. The
    run's thread may still be stuck in a call; its trace so far is kept."""
    job = item.job
    model_id = job.spec.model.partition("/")[2] if job.spec.model else None
    return RunOutcome(
        job, job.spec.label, model_id, item.recorder.partial(), status, kind, error,
        elapsed_s=elapsed,
    )  # fmt: skip


@dataclass
class _Running:
    job: RunJob
    started: float
    recorder: EpisodeRecorder = field(default_factory=EpisodeRecorder)
    # Set when the run is abandoned (watchdog) or the experiment stops (Ctrl+C, an error):
    # its thread makes no further call, even if a stuck request returns later.
    stop: threading.Event = field(default_factory=threading.Event)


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
    on_event: EventSink | None = None,
    run_timeout: float | None = DEFAULT_RUN_TIMEOUT_SECONDS,
    watchdog_grace: float = WATCHDOG_GRACE_SECONDS,
) -> list[StoredRun]:
    """Execute jobs (up to `workers` at a time); store and evaluate them on this thread.

    Every job that starts is stored, including those left incomplete once the budget runs
    out. When the breaker trips, jobs not yet started are skipped and not stored (a resume
    starts them); runs already in flight finish and are stored. Likewise, once a model's
    quota is exhausted, that model's jobs not yet started are skipped.

    Each run has `run_timeout` seconds of wall-clock time. Adapters stop at the deadline on
    their own (request timeouts and retry waits are clipped to it); if a call ignores that and
    the run is still going `watchdog_grace` seconds later, it is recorded as an infra_error
    timeout and its thread is abandoned (worker threads are daemons, so they never hold up
    exit).

    On KeyboardInterrupt (Ctrl+C) no new call is made, runs in flight are stored as
    incomplete ("interrupted"), and the KeyboardInterrupt is re-raised for the caller to
    finish up. A resume retries those runs.
    """
    # The heartbeat writes from its own thread, so it needs an engine (not a connection).
    bind = session.get_bind()
    beat = (
        Heartbeat(bind, experiment_id)
        if experiment_id is not None and isinstance(bind, Engine)
        else None
    )
    with beat or nullcontext():
        return _run_jobs(
            session, jobs, experiment_id=experiment_id, judge=judge, workers=workers,
            budget=budget, limits=limits, breaker=breaker, on_stored=on_stored,
            on_event=on_event, run_timeout=run_timeout, watchdog_grace=watchdog_grace,
        )  # fmt: skip


def _run_jobs(
    session: Session,
    jobs: Sequence[RunJob],
    *,
    experiment_id: int | None,
    judge: RubricJudge | None,
    workers: int,
    budget: Budget | None,
    limits: RateLimits | None,
    breaker: CircuitBreaker | None,
    on_stored: Callable[[StoredRun], None] | None,
    on_event: EventSink | None,
    run_timeout: float | None,
    watchdog_grace: float,
) -> list[StoredRun]:
    stop = threading.Event()  # the whole experiment: Ctrl+C or an error (and the judge)
    finished: queue.Queue[tuple[int, RunOutcome | BaseException]] = queue.Queue()
    pending = deque(enumerate(jobs))
    running: dict[int, _Running] = {}
    stored: list[StoredRun] = []

    def worker(index: int, item: _Running) -> None:
        job = item.job
        try:
            label = _run_label(job, f"{index + 1}/{len(jobs)}")
            result: RunOutcome | BaseException = execute(
                job,
                budget,
                limits,
                run_timeout=run_timeout,
                stop=item.stop,
                on_event=on_event,
                label=label,
                recorder=item.recorder,
            )
        except BaseException as exc:  # handed to the main thread, which re-raises it
            result = exc
        finished.put((index, result))

    def record(outcome: RunOutcome) -> None:
        if breaker is not None:
            breaker.record(outcome)
        item = _store(session, outcome, experiment_id, judge, stop, on_event, run_timeout)
        stored.append(item)
        if on_stored:
            on_stored(item)

    try:
        while pending or running:
            while pending and len(running) < max(1, workers):
                if breaker is not None and breaker.tripped is not None:
                    pending.clear()  # not started, not stored: a resume starts them
                    break
                index, job = pending.popleft()
                if breaker is not None and breaker.skips(job):
                    continue  # its model's quota is exhausted: not stored, a resume starts it
                item = _Running(job, time.monotonic())
                running[index] = item
                threading.Thread(
                    target=worker,
                    args=(index, item),
                    name=f"run-{index + 1}",
                    daemon=True,
                ).start()
            if not running:
                break
            try:
                index, result = finished.get(timeout=WATCHDOG_POLL_SECONDS)
            except queue.Empty:
                _watchdog(running, run_timeout, watchdog_grace, record)
                continue
            if running.pop(index, None) is None:
                continue  # abandoned by the watchdog; its late result is discarded
            if isinstance(result, BaseException):
                raise result  # a config error or a harness bug
            record(result)
    except KeyboardInterrupt:
        _stop_all(stop, running)  # every run still going stops at its next call or wait
        _save_interrupted(running, record)
        raise
    finally:
        _stop_all(stop, running)
    return sorted(stored, key=lambda s: s.run_id)


def _stop_all(stop: threading.Event, running: dict[int, _Running]) -> None:
    stop.set()
    for item in running.values():
        item.stop.set()


def _watchdog(
    running: dict[int, _Running],
    run_timeout: float | None,
    grace: float,
    record: Callable[[RunOutcome], None],
) -> None:
    if run_timeout is None:
        return
    now = time.monotonic()
    for index, item in list(running.items()):
        elapsed = now - item.started
        if elapsed > run_timeout + grace:
            del running[index]
            item.stop.set()  # if the stuck call ever returns, the run makes no further call
            record(
                _runner_outcome(
                    item,
                    "infra_error",
                    "timeout",
                    f"RunTimeout: run exceeded its {run_timeout:.0f}s wall-clock limit; a model "
                    f"call did not return within {grace:.0f}s after that, so it was abandoned",
                    elapsed,
                )
            )


def _save_interrupted(running: dict[int, _Running], record: Callable[[RunOutcome], None]) -> None:
    """Store every run in flight as incomplete. A second Ctrl+C is ignored meanwhile."""
    main = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN) if main else None
    try:
        now = time.monotonic()
        for index, item in list(running.items()):
            del running[index]
            item.stop.set()
            record(
                _runner_outcome(
                    item,
                    "incomplete",
                    "interrupted",
                    "stopped by the user (Ctrl+C) while the run was in progress",
                    now - item.started,
                )
            )
    finally:
        if main:
            signal.signal(signal.SIGINT, previous)


def _store(
    session: Session,
    outcome: RunOutcome,
    experiment_id: int | None,
    judge: RubricJudge | None,
    stop: threading.Event | None = None,
    on_event: EventSink | None = None,
    run_timeout: float | None = None,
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
    if outcome.status != "completed" or outcome.trace is None:
        return StoredRun(run_id, outcome, None)  # stored for debugging, never evaluated
    # Evaluate the stored copy, so live results and later re-evaluations share one path.
    evaluation = evaluate_run(session, run_id)
    judge_error = None
    if judge is not None and outcome.trace.final_answer:
        context = CallContext(
            run=f"judge run {run_id} {job.bundle.scenario.id} #{job.repeat}",
            deadline=time.monotonic() + run_timeout if run_timeout is not None else None,
            limit_s=run_timeout,
            stop=stop,
            on_event=on_event,
            role="judge",
        )
        try:
            with call_context(context):
                result = judge.judge(job.bundle.scenario, load_trace(session, run_id))
            save_judge_result(session, run_id, result)
        except LLMConfigError:
            raise
        except Exception as exc:  # JudgeError or a provider error: the judge is optional
            judge_error = describe_error(exc)
        finally:
            save_llm_calls(session, run_id, context.recorded())  # failed calls included
    return StoredRun(run_id, outcome, evaluation, judge_error)
