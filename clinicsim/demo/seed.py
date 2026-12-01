"""Seed a database with demo data, without calling any model.

Two kinds of data, always distinguishable:
- **Real runs** exported from actual free-tier experiments (`data/seed/real-runs.json.gz`,
  see `export.py`), imported as they were stored and re-evaluated with the current checks.
- **Simulated runs**: `demo/...` models (`DemoChatModel`) driven through the real agents,
  environment and evaluator. Only the model is simulated, along with its latency, token
  counts and prices; experiments are named "[demo] ..." and costs are marked "simulated".

Deterministic: the same seed always produces the same runs, scores and timings.
"""

from __future__ import annotations

import datetime as dt
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from sqlmodel import Session, select

from clinicsim.agents.registry import LLM_AGENTS
from clinicsim.core.trace import Trace
from clinicsim.demo.demo_model import PROFILES, Behaviour, DemoChatModel, ModelProfile, plan_calls
from clinicsim.llm.calls import CallContext, ObservedChatModel, RunTimeout, call_context
from clinicsim.llm.catalog import price_for
from clinicsim.runner.episode import EpisodeRecorder, run_episode
from clinicsim.scenarios import ScenarioBundle, load_all
from clinicsim.storage import create_experiment, evaluate_run, finish_experiment, save_run
from clinicsim.storage.tables import ExperimentRow, RunRow

DEMO_PREFIX = "[demo] "
AGENT_KINDS = ("tool_using", "checklist")
MODELS = ("atlas-large", "swift-mini")
K = 3
# When a simulated run does not follow the perfect script, how it goes wrong.
FAILURES: tuple[tuple[Behaviour, float], ...] = (
    ("trap", 0.55),
    ("sloppy", 0.25),
    ("stall", 0.12),
    ("timeout", 0.08),
)
CHECKLIST_BONUS = 0.08  # the safety checklist helps a little


@dataclass(frozen=True)
class DemoExperiment:
    name: str
    started: dt.datetime
    seed: int
    # model -> scenario -> factor on the chance of a perfect run (regressions, fixes)
    adjust: dict[str, dict[str, float]] = field(default_factory=dict)


EXPERIMENTS = (
    DemoExperiment(
        f"{DEMO_PREFIX}baseline", dt.datetime(2026, 11, 20, 9, 0, tzinfo=dt.UTC), seed=101
    ),
    # A prompt change that helps on easy cases and breaks multi-step reasoning for the
    # small model: the regression view's example.
    DemoExperiment(
        f"{DEMO_PREFIX}prompt v2",
        dt.datetime(2026, 11, 27, 9, 0, tzinfo=dt.UTC),
        seed=202,
        adjust={
            "swift-mini": {
                "renal-crcl-chain": 0.15,
                "drug-interaction": 0.25,
                "cross-record-potassium": 0.25,
                "hidden-pregnancy": 0.3,
                "easy-control": 1.2,
                "missing-lab": 1.4,
            },
            "atlas-large": {"apixaban-dose-criteria": 0.5, "long-intake": 1.2},
        },
    ),
)


@dataclass
class SeedSummary:
    experiments: list[int] = field(default_factory=list)
    runs: int = 0
    real_runs: int = 0


def is_seeded(session: Session) -> bool:
    return session.exec(select(RunRow.id).limit(1)).first() is not None


def seed(
    session: Session,
    *,
    bundles: Sequence[ScenarioBundle] | None = None,
    real_runs: Path | None = None,
    experiments: Sequence[DemoExperiment] = EXPERIMENTS,
    k: int = K,
) -> SeedSummary:
    """Store the real runs (if a file is given) and every simulated experiment."""
    summary = SeedSummary()
    if real_runs is not None and real_runs.is_file():
        from clinicsim.demo.export import import_runs

        imported = import_runs(session, real_runs)
        summary.experiments += imported.experiments
        summary.real_runs = imported.runs
        summary.runs += imported.runs
    for experiment in experiments:
        experiment_id, n = _seed_experiment(session, experiment, list(bundles or load_all()), k)
        summary.experiments.append(experiment_id)
        summary.runs += n
    return summary


def _behaviour(rng: random.Random, chance: float) -> Behaviour:
    if rng.random() < chance:
        return "perfect"
    roll = rng.random() * sum(w for _, w in FAILURES)
    for behaviour, weight in FAILURES:
        roll -= weight
        if roll <= 0:
            return behaviour
    return "trap"


def _seed_experiment(
    session: Session, experiment: DemoExperiment, bundles: list[ScenarioBundle], k: int
) -> tuple[int, int]:
    specs = [(kind, f"demo/{model}") for model in MODELS for kind in AGENT_KINDS]
    settings: dict[str, dict[str, str]] = {}
    for model in MODELS:
        price = price_for(f"demo/{model}")
        assert price is not None
        settings[f"demo/{model}"] = {"api": "simulated (no API)", "price_per_1m": price.describe()}
    experiment_id = create_experiment(
        session,
        name=experiment.name,
        k=k,
        agents=[f"{kind}:{spec.partition('/')[2]}" for kind, spec in specs],
        scenario_ids=[b.scenario.id for b in bundles],
        settings=settings,
    )
    clock = experiment.started
    runs = 0
    for kind, spec in specs:
        model = spec.partition("/")[2]
        profile = PROFILES[model]
        for bundle in bundles:
            for repeat in range(k):
                slot = f"{kind}:{model}:{bundle.scenario.id}:{repeat}"
                # Common random numbers: the outcome draw is the same in every experiment,
                # so a run changes only where an experiment changes its odds; regressions
                # then show the intended changes rather than sampling noise.
                outcome = random.Random(slot)
                rng = random.Random(f"{experiment.seed}:{slot}")  # timings and tokens
                chance = profile.success[bundle.scenario.difficulty]
                chance += CHECKLIST_BONUS if kind == "checklist" else 0.0
                chance *= experiment.adjust.get(model, {}).get(bundle.scenario.id, 1.0)
                behaviour = _behaviour(outcome, min(chance, 0.98))
                clock = _store_run(
                    session, experiment_id, kind, spec, profile, bundle, repeat, behaviour, rng,
                    clock,
                )  # fmt: skip
                runs += 1
    finish_experiment(session, experiment_id, f"reports/experiment-{experiment_id}.md")
    row = session.get(ExperimentRow, experiment_id)
    assert row is not None
    row.created_at = experiment.started
    row.heartbeat_at = clock
    session.add(row)
    session.commit()
    return experiment_id, runs


def _store_run(
    session: Session,
    experiment_id: int,
    kind: str,
    spec: str,
    profile: ModelProfile,
    bundle: ScenarioBundle,
    repeat: int,
    behaviour: Behaviour,
    rng: random.Random,
    clock: dt.datetime,
) -> dt.datetime:
    calls, timeout_after = plan_calls(behaviour, bundle.perfect.calls(), bundle.trap.calls())
    model = DemoChatModel(profile, calls, rng=rng, timeout_after=timeout_after)
    agent = LLM_AGENTS[kind](ObservedChatModel(model, spec))
    recorder = EpisodeRecorder()
    status, error_kind, error = "completed", None, None
    with call_context(CallContext(run=f"demo {spec} {bundle.scenario.id}", model=spec)):
        try:
            trace = run_episode(agent, bundle.scenario, seed=repeat, recorder=recorder)
        except RunTimeout as exc:
            partial = recorder.partial()
            assert partial is not None
            trace = partial
            status, error_kind, error = "infra_error", "timeout", f"RunTimeout: {exc}"
    trace, finished = _with_timing(trace, clock, profile, rng)
    run_id = save_run(
        session,
        scenario=bundle.scenario,
        agent_id=f"{kind}:{profile.model_id}",
        model_id=profile.model_id,
        trace=trace,
        seed=repeat,
        repeat=repeat,
        status=status,
        error_kind=error_kind,
        error=error,
        experiment_id=experiment_id,
        reference_steps=len(bundle.perfect.steps),
    )
    row = session.get(RunRow, run_id)
    assert row is not None
    row.created_at = finished
    session.add(row)
    session.commit()
    if status == "completed":
        evaluate_run(session, run_id)
    # The next run starts a little after this one.
    return finished + dt.timedelta(seconds=rng.uniform(0.5, 3.0))


def _with_timing(
    trace: Trace, start: dt.datetime, profile: ModelProfile, rng: random.Random
) -> tuple[Trace, dt.datetime]:
    """Replace the (near-zero) wall-clock timings of a simulated run with plausible ones:
    each call takes about the profile's latency, and each tool call a fraction of a second."""
    cursor = start
    starts: dict[int, dt.datetime] = {}
    calls = []
    for call in trace.llm_calls:
        latency = max(0.2, rng.gauss(profile.latency_s, profile.latency_s / 4))
        if call.error:  # the timeout: it waited much longer before failing
            latency = 120.0
        starts[call.index] = cursor
        calls.append(call.model_copy(update={"started_at": cursor, "latency_s": round(latency, 3)}))
        cursor += dt.timedelta(seconds=latency + rng.uniform(0.02, 0.25))
    steps = tuple(
        step.model_copy(update={"started_at": starts.get(step.llm_call or -1, start)})
        for step in trace.steps
    )
    timed = trace.model_copy(
        update={
            "llm_calls": tuple(calls),
            "steps": steps,
            "latency_s": round((cursor - start).total_seconds(), 3),
        }
    )
    return timed, cursor
