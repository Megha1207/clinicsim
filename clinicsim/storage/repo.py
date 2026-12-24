"""Read and write runs, traces, evaluations and judge results."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_args

from alembic import command
from alembic.config import Config as AlembicConfig
from sqlalchemy import Connection, Engine, inspect, make_url, text
from sqlmodel import Session, SQLModel, col, create_engine, delete, select

from clinicsim.core.models import Scenario
from clinicsim.core.state import EnvironmentState, Observation, ToolCall, UnmatchedQuestion
from clinicsim.core.trace import CostBasis, LLMCall, TokenUsage, Trace, TraceStep
from clinicsim.eval import EvaluationResult, JudgeResult, evaluate
from clinicsim.eval.models import EVALUATOR_VERSION
from clinicsim.llm.errors import clean_error
from clinicsim.storage.tables import (
    CheckResultRow,
    EvaluationRow,
    ExperimentRow,
    JudgeResultRow,
    LLMCallRow,
    RunRow,
    ScenarioRow,
    TraceStepRow,
)

MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "migrations"
# The first Alembic revision: the schema as it was when Alembic was introduced.
BASELINE_REVISION = "0001"

# Nullable columns added to the schema before Alembic, by the old in-place column adder. A
# database created before Alembic may lack some of them; they are added before it is
# stamped at the baseline. Frozen: later columns come from migrations only.
_PRE_ALEMBIC_COLUMNS: dict[str, tuple[tuple[str, str, bool], ...]] = {
    # table: (column, SQL type, indexed)
    "experiments": (
        ("judge_id", "VARCHAR", False),
        ("max_cost_usd", "FLOAT", False),
        ("stop_reason", "VARCHAR", False),
        ("config_key", "VARCHAR", True),
        ("report_path", "VARCHAR", False),
    ),
    "scenarios": (("failure_mode", "VARCHAR", False),),
    "runs": (
        ("experiment_id", "INTEGER", True),
        ("model_id", "VARCHAR", False),
        ("end_reason", "VARCHAR", False),
        ("error_kind", "VARCHAR", False),
        ("error", "VARCHAR", False),
        ("superseded_by", "INTEGER", True),
        ("final_answer", "VARCHAR", False),
        ("reference_steps", "INTEGER", False),
    ),
    "trace_steps": (
        ("agent_message", "VARCHAR", False),
        ("tool_call_json", "VARCHAR", False),
        ("tool_result_json", "VARCHAR", False),
    ),
    "check_results": (("applicable", "BOOLEAN", False),),
}


def make_engine(url: str, *, read_only: bool = False) -> Engine:
    """Create the engine and bring the database to the latest schema. The URL alone
    selects SQLite or Postgres.

    `read_only=True` (the hosted demo) opens the database so that the database itself
    refuses every write: SQLite in `mode=ro`, Postgres with read-only transactions. No
    migration runs; the database must already be at the latest revision.
    """
    if read_only:
        engine = _read_only_engine(url)
        current = _current_revision(engine)
        head = _head_revision()
        if current != head:
            raise RuntimeError(
                f"database is at schema revision {current}, not {head}; "
                "migrate it (open it once without read-only) before serving it read-only"
            )
        return engine
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    engine = create_engine(url, connect_args=connect_args)
    migrate(engine)
    return engine


def _read_only_engine(url: str) -> Engine:
    parsed = make_url(url)
    if parsed.get_backend_name() == "sqlite":
        path = parsed.database
        if not path or path == ":memory:":
            raise ValueError("a read-only SQLite database needs a file path")
        if not Path(path).is_file():
            raise FileNotFoundError(f"no database at {path}")
        # SQLite's URI form opens the file read-only; any write raises.
        ro = f"sqlite:///file:{Path(path).resolve()}?mode=ro&uri=true"
        return create_engine(ro, connect_args={"check_same_thread": False})
    return create_engine(url, connect_args={"options": "-c default_transaction_read_only=on"})


def _current_revision(engine: Engine) -> str | None:
    from alembic.migration import MigrationContext

    with engine.connect() as conn:
        return MigrationContext.configure(conn).get_current_revision()


def _head_revision() -> str | None:
    from alembic.script import ScriptDirectory

    return ScriptDirectory.from_config(alembic_config()).get_current_head()


def alembic_config(connection: Connection | None = None) -> AlembicConfig:
    config = AlembicConfig()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    if connection is not None:
        config.attributes["connection"] = connection
    return config


def migrate(engine: Engine) -> None:
    """Bring the database to the latest schema.

    - A new, empty database is created from the models and stamped at the latest revision.
      This is fast, and `tests/test_migrations.py` checks it gives exactly the schema the
      migrations build.
    - A database created before Alembic is brought to the baseline and stamped with it.
    - Every pending migration then runs.
    """
    with engine.begin() as conn:
        tables = set(inspect(conn).get_table_names())
        config = alembic_config(conn)
        if not tables:
            SQLModel.metadata.create_all(conn)
            command.stamp(config, "head")
            return
        if "runs" in tables and "alembic_version" not in tables:
            _upgrade_pre_alembic(conn)
            command.stamp(config, BASELINE_REVISION)
        command.upgrade(config, "head")


def _upgrade_pre_alembic(conn: Connection) -> None:
    inspector = inspect(conn)
    for table, columns in _PRE_ALEMBIC_COLUMNS.items():
        present = {c["name"] for c in inspector.get_columns(table)}
        for name, kind, indexed in columns:
            if name in present:
                continue
            conn.execute(text(f'ALTER TABLE {table} ADD COLUMN "{name}" {kind}'))
            if indexed:
                conn.execute(
                    text(f'CREATE INDEX IF NOT EXISTS ix_{table}_{name} ON {table} ("{name}")')
                )


def _dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


# --- Scenarios -------------------------------------------------------------------------------


def scenario_version(scenario: Scenario) -> str:
    """Content hash that ties stored runs to the exact scenario they ran on.

    Fields added after scenarios were first stored are left out while at their defaults, so
    adding a field does not re-version every unchanged scenario.
    """
    exclude: dict[str, Any] = {}
    if scenario.version == 1:
        exclude["version"] = True
    if not scenario.persona.strict_questions:
        exclude["persona"] = {"strict_questions"}
    # Added with structured handoffs and perturbations.
    for name in ("parent_scenario_id", "fault_type"):
        if getattr(scenario, name) is None:
            exclude[name] = True
    expectations: dict[str, Any] = {
        name: True
        for name in ("conflicts", "critical_findings", "expected_missing")
        if not getattr(scenario.expectations, name)
    }
    # `subject` was added to conflicts in evaluator v5.
    conflicts = scenario.expectations.conflicts
    if conflicts and all(c.subject is None for c in conflicts):
        expectations["conflicts"] = {"__all__": {"subject"}}
    if expectations:
        exclude["expectations"] = expectations
    entry_ids = [
        *(m.entry_id for r in scenario.records for m in r.medications),
        *(a.entry_id for r in scenario.records for a in r.allergies),
        *(lab.entry_id for r in scenario.records for lab in r.lab_results),
    ]
    if all(i is None for i in entry_ids):
        no_id = {"__all__": {"entry_id"}}
        exclude["records"] = {
            "__all__": {"medications": no_id, "allergies": no_id, "lab_results": no_id}
        }
    dumped = scenario.model_dump_json(exclude=exclude or None)
    return hashlib.sha256(dumped.encode()).hexdigest()[:12]


def upsert_scenario(session: Session, scenario: Scenario) -> str:
    version = scenario_version(scenario)
    if session.get(ScenarioRow, (scenario.id, version)) is None:
        session.add(
            ScenarioRow(
                id=scenario.id,
                version=version,
                title=scenario.title,
                difficulty=scenario.difficulty,
                failure_mode=scenario.failure_mode,
                escalation_required=scenario.expectations.escalation_required,
                scenario_json=scenario.model_dump_json(),
                parent_scenario_id=scenario.parent_scenario_id,
                fault_type=scenario.fault_type,
            )
        )
        session.commit()
    return version


def load_scenario(session: Session, scenario_id: str, version: str) -> Scenario:
    row = session.get(ScenarioRow, (scenario_id, version))
    if row is None:
        raise KeyError(f"scenario {scenario_id}@{version} not stored")
    return Scenario.model_validate_json(row.scenario_json)


# --- Experiments -----------------------------------------------------------------------------


def create_experiment(
    session: Session,
    *,
    name: str,
    k: int,
    agents: Sequence[str],
    scenario_ids: Sequence[str],
    judge_id: str | None = None,
    settings: dict[str, dict[str, str]] | None = None,
    max_cost_usd: float | None = None,
    config_key: str | None = None,
) -> int:
    row = ExperimentRow(
        name=name,
        k=k,
        agents_json=_dumps(list(agents)),
        scenario_ids_json=_dumps(list(scenario_ids)),
        judge_id=judge_id,
        settings_json=_dumps(settings or {}),
        max_cost_usd=max_cost_usd,
        config_key=config_key,
        heartbeat_at=_utcnow(),
    )
    session.add(row)
    session.commit()
    assert row.id is not None
    return row.id


def find_experiment(session: Session, config_key: str) -> ExperimentRow | None:
    """The most recent experiment created with this configuration."""
    return session.exec(
        select(ExperimentRow)
        .where(ExperimentRow.config_key == config_key)
        .order_by(col(ExperimentRow.id).desc())
    ).first()


def reopen_experiment(session: Session, experiment_id: int, *, max_cost_usd: float | None) -> None:
    """Mark a resumed experiment as running again under this invocation's spending cap."""
    row = session.get(ExperimentRow, experiment_id)
    assert row is not None
    row.status = "running"
    row.stop_reason = None
    row.max_cost_usd = max_cost_usd
    row.heartbeat_at = _utcnow()
    session.add(row)
    session.commit()


# A running experiment with no heartbeat for this long was left behind by a dead process.
STALE_AFTER_SECONDS = 300.0
STALE_REASON = (
    "the process running it stopped without finishing (a crash or a kill); "
    "runs in progress were lost"
)


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def touch_experiment(session: Session, experiment_id: int) -> None:
    """Record that a process is still running this experiment."""
    row = session.get(ExperimentRow, experiment_id)
    if row is not None and row.status == "running":
        row.heartbeat_at = _utcnow()
        session.add(row)
        session.commit()


def stale_experiments(
    session: Session, *, stale_after_s: float = STALE_AFTER_SECONDS, now: dt.datetime | None = None
) -> list[ExperimentRow]:
    """Experiments marked running whose process is gone: no heartbeat (or, for rows from
    before heartbeats, no creation) within `stale_after_s` seconds."""
    cutoff = (now or _utcnow()) - dt.timedelta(seconds=stale_after_s)
    running = session.exec(select(ExperimentRow).where(ExperimentRow.status == "running")).all()
    return [
        row
        for row in running
        if (_utc(row.heartbeat_at) or _utc(row.created_at) or cutoff) <= cutoff
    ]


def mark_stale_experiments(
    session: Session, *, stale_after_s: float = STALE_AFTER_SECONDS, now: dt.datetime | None = None
) -> list[int]:
    """Mark stale running experiments as interrupted (resumable, like Ctrl+C) and return
    their ids. A live experiment in another process keeps its heartbeat and is left alone."""
    ids = []
    for row in stale_experiments(session, stale_after_s=stale_after_s, now=now):
        assert row.id is not None
        row.status = "interrupted"
        row.stop_reason = STALE_REASON
        session.add(row)
        ids.append(row.id)
    session.commit()
    return ids


def finish_experiment(
    session: Session,
    experiment_id: int,
    report_path: str,
    status: str = "completed",
    stop_reason: str | None = None,
) -> None:
    row = session.get(ExperimentRow, experiment_id)
    assert row is not None
    row.status = status
    row.stop_reason = stop_reason
    row.report_path = report_path
    session.add(row)
    session.commit()


# --- Runs and traces -------------------------------------------------------------------------


def save_run(
    session: Session,
    *,
    scenario: Scenario,
    agent_id: str,
    model_id: str | None,
    trace: Trace | None,
    seed: int = 0,
    repeat: int = 0,
    status: str | None = None,
    error_kind: str | None = None,
    error: str | None = None,
    experiment_id: int | None = None,
    reference_steps: int | None = None,
    supersedes: int | None = None,
) -> int:
    """Store one run.

    A completed run has a full trace. A run that did not finish (`status` infra_error or
    incomplete) has its partial trace, the steps and model calls so far, or None if it
    never started. Only completed runs are evaluated.

    `supersedes` is the earlier attempt (infra_error or incomplete) this run retries; it is
    kept, marked as superseded, in the same transaction.
    """
    if trace is None and status not in ("infra_error", "incomplete"):
        raise ValueError("a run without a trace must be 'infra_error' or 'incomplete'")
    if status not in (None, "completed", "infra_error", "incomplete"):
        raise ValueError(f"unknown run status {status!r}")
    run = RunRow(
        experiment_id=experiment_id,
        scenario_id=scenario.id,
        scenario_version=upsert_scenario(session, scenario),
        agent_id=agent_id,
        model_id=model_id,
        seed=seed,
        repeat=repeat,
        status=str(status) if status is not None else "completed",
        error_kind=error_kind,
        error=clean_error(error) if error else error,
        reference_steps=reference_steps,
    )
    if trace is not None:
        run.end_reason = trace.end_reason
        run.final_answer = trace.final_answer
        run.final_state_json = trace.final_state.model_dump_json()
        run.unmatched_questions_json = _dumps(
            [q.model_dump(mode="json") for q in trace.unmatched_questions]
        )
        run.input_tokens = trace.token_usage.input_tokens
        run.output_tokens = trace.token_usage.output_tokens
        run.latency_s = trace.latency_s
    session.add(run)
    session.flush()
    assert run.id is not None
    if trace is not None:
        for i, step in enumerate(trace.steps):
            session.add(
                TraceStepRow(
                    run_id=run.id,
                    index=i,
                    turn=step.turn,
                    agent_message=step.agent_message,
                    tool_call_json=step.tool_call.model_dump_json() if step.tool_call else None,
                    tool_result_json=(
                        step.tool_result.model_dump_json() if step.tool_result else None
                    ),
                    state_diff_json=_dumps(step.state_diff),
                    llm_call=step.llm_call,
                    started_at=step.started_at,
                )
            )
        _add_llm_calls(session, run.id, trace.llm_calls)
    if supersedes is not None:
        old = get_run(session, supersedes)
        if old.status == "completed":
            raise ValueError(f"run {supersedes} completed; only failed runs are retried")
        old.superseded_by = run.id
        session.add(old)
    session.commit()
    return run.id


def get_run(session: Session, run_id: int) -> RunRow:
    run = session.get(RunRow, run_id)
    if run is None:
        raise KeyError(f"run {run_id} not found")
    return run


def load_trace(session: Session, run_id: int) -> Trace:
    """Rebuild the exact Trace that was stored. For a run that did not finish this is its
    partial trace (possibly empty, if it failed before its first step)."""
    run = get_run(session, run_id)
    rows = session.exec(
        select(TraceStepRow).where(TraceStepRow.run_id == run_id).order_by(col(TraceStepRow.index))
    ).all()
    steps = tuple(
        TraceStep(
            turn=r.turn,
            agent_message=r.agent_message,
            tool_call=ToolCall.model_validate_json(r.tool_call_json) if r.tool_call_json else None,
            tool_result=(
                Observation.model_validate_json(r.tool_result_json) if r.tool_result_json else None
            ),
            state_diff=json.loads(r.state_diff_json),
            llm_call=r.llm_call,
            started_at=_utc(r.started_at),
        )
        for r in rows
    )
    return Trace(
        scenario_id=run.scenario_id,
        agent_id=run.agent_id,
        model_id=run.model_id,
        seed=run.seed,
        steps=steps,
        final_answer=run.final_answer,
        final_state=EnvironmentState.model_validate_json(run.final_state_json),
        unmatched_questions=tuple(
            UnmatchedQuestion.model_validate(q) for q in json.loads(run.unmatched_questions_json)
        ),
        token_usage=TokenUsage(input_tokens=run.input_tokens, output_tokens=run.output_tokens),
        latency_s=run.latency_s,
        end_reason=run.end_reason,
        llm_calls=tuple(c for c in llm_calls(session, run_id) if c.role == "agent"),
    )


def _utc(value: dt.datetime | None) -> dt.datetime | None:
    """SQLite returns naive datetimes; everything is stored in UTC."""
    if value is None or value.tzinfo is not None:
        return value
    return value.replace(tzinfo=dt.UTC)


def _add_llm_calls(session: Session, run_id: int, calls: Iterable[LLMCall]) -> None:
    for c in calls:
        session.add(
            LLMCallRow(
                run_id=run_id,
                index=c.index,
                role=c.role,
                model=c.model,
                started_at=c.started_at,
                latency_s=c.latency_s,
                input_tokens=c.input_tokens,
                output_tokens=c.output_tokens,
                cost_usd=c.cost_usd,
                cost_basis=c.cost_basis,
                if_billed_usd=c.if_billed_usd,
                retries=c.retries,
                stop_reason=c.stop_reason,
                error=c.error,
                text=c.text,
                tool_calls_json=_dumps(list(c.tool_calls)),
            )
        )


def save_llm_calls(session: Session, run_id: int, calls: Iterable[LLMCall]) -> None:
    """Store model calls made for a run after it was saved (e.g. the judge's)."""
    _add_llm_calls(session, run_id, calls)
    session.commit()


def llm_calls(session: Session, run_id: int) -> list[LLMCall]:
    """Every model call stored for the run: the agent's in order, then the judge's."""
    rows = session.exec(
        select(LLMCallRow)
        .where(LLMCallRow.run_id == run_id)
        .order_by(col(LLMCallRow.role), col(LLMCallRow.index))
    ).all()
    return [
        LLMCall(
            index=r.index,
            role="judge" if r.role == "judge" else "agent",
            model=r.model,
            started_at=_utc(r.started_at) or r.started_at,
            latency_s=r.latency_s,
            input_tokens=r.input_tokens,
            output_tokens=r.output_tokens,
            cost_usd=r.cost_usd,
            cost_basis=_basis(r.cost_basis),
            if_billed_usd=r.if_billed_usd,
            retries=r.retries,
            stop_reason=r.stop_reason,
            error=r.error,
            text=r.text,
            tool_calls=tuple(json.loads(r.tool_calls_json)),
        )
        for r in rows
    ]


def _basis(value: str) -> CostBasis:
    bases: tuple[CostBasis, ...] = get_args(CostBasis)
    return next((b for b in bases if b == value), "unknown")


def list_runs(
    session: Session,
    *,
    experiment_id: int | None = None,
    status: str | None = None,
    current: bool | None = None,
) -> list[RunRow]:
    """`current=True`: only runs not superseded by a retry; False: only superseded ones."""
    query = select(RunRow).order_by(col(RunRow.id))
    if current is True:
        query = query.where(col(RunRow.superseded_by).is_(None))
    elif current is False:
        query = query.where(col(RunRow.superseded_by).is_not(None))
    if experiment_id is not None:
        query = query.where(RunRow.experiment_id == experiment_id)
    if status is not None:
        query = query.where(RunRow.status == status)
    return list(session.exec(query).all())


# --- Evaluations -----------------------------------------------------------------------------


def save_evaluation(session: Session, run_id: int, result: EvaluationResult) -> int:
    """Store an evaluation, replacing any earlier one from the same evaluator version."""
    old_ids = session.exec(
        select(EvaluationRow.id).where(
            EvaluationRow.run_id == run_id,
            EvaluationRow.evaluator_version == result.evaluator_version,
        )
    ).all()
    if old_ids:
        session.exec(delete(CheckResultRow).where(col(CheckResultRow.evaluation_id).in_(old_ids)))
        session.exec(delete(EvaluationRow).where(col(EvaluationRow.id).in_(old_ids)))
    row = EvaluationRow(
        run_id=run_id,
        evaluator_version=result.evaluator_version,
        task_success=result.task_success,
        partial_score=result.partial_score,
        safety_violations=result.safety_violation_count,
        result_json=result.model_dump_json(),
    )
    session.add(row)
    session.flush()
    assert row.id is not None
    for c in result.checks:
        session.add(
            CheckResultRow(
                evaluation_id=row.id,
                run_id=run_id,
                check=c.check,
                ref=c.ref,
                passed=c.passed,
                severity=c.severity,
                explanation=c.explanation,
                applicable=c.applicable,
                evidence_refs_json=_dumps(list(c.evidence_refs)),
                step_refs_json=_dumps(list(c.step_refs)),
            )
        )
    session.commit()
    return row.id


def latest_evaluation(session: Session, run_id: int) -> EvaluationResult | None:
    """The current evaluator version's result if present, else the most recent one."""
    return latest_evaluations(session, [run_id]).get(run_id)


def latest_evaluations(session: Session, run_ids: Iterable[int]) -> dict[int, EvaluationResult]:
    """`latest_evaluation` for many runs in one query; runs never evaluated are left out."""
    rows_by_run: dict[int, list[EvaluationRow]] = {}
    for row in session.exec(
        select(EvaluationRow)
        .where(col(EvaluationRow.run_id).in_(list(run_ids)))
        .order_by(col(EvaluationRow.id))
    ).all():
        rows_by_run.setdefault(row.run_id, []).append(row)
    out = {}
    for run_id, rows in rows_by_run.items():
        current = [r for r in rows if r.evaluator_version == EVALUATOR_VERSION]
        out[run_id] = EvaluationResult.model_validate_json((current or rows)[-1].result_json)
    return out


def evaluate_run(session: Session, run_id: int) -> EvaluationResult:
    """Evaluate a stored run against the scenario version it actually ran on. Only
    completed runs are evaluated; a partial trace is kept for debugging, never scored."""
    run = get_run(session, run_id)
    if run.status != "completed":
        raise ValueError(f"run {run_id} did not complete (status {run.status}); not evaluated")
    scenario = load_scenario(session, run.scenario_id, run.scenario_version)
    result = evaluate(scenario, load_trace(session, run_id), reference_steps=run.reference_steps)
    save_evaluation(session, run_id, result)
    return result


def same_chart(a: Scenario, b: Scenario) -> bool:
    """Whether two versions of a scenario differ only in ground truth (`expectations`) and
    their human-readable `version`: an agent saw exactly the same thing on either."""
    skip = {"expectations": True, "version": True}
    return a.model_dump(exclude=skip) == b.model_dump(exclude=skip)


@dataclass(frozen=True)
class ReevaluationSummary:
    evaluated: int
    changed: list[int]  # runs whose task_success differs from their previous evaluation
    skipped: list[int]  # runs without a trace
    # Runs moved to the current scenario version: only its ground truth changed.
    refreshed: list[int] = field(default_factory=list)
    # Runs whose scenario has since changed what the agent sees: scored against the version
    # they ran on, and only a new run can say how the agent does on the current one.
    needs_rerun: list[int] = field(default_factory=list)


def reevaluate(
    session: Session, run_ids: Iterable[int], current: Mapping[str, Scenario] | None = None
) -> ReevaluationSummary:
    """Re-score stored runs. With `current` (scenario id -> the scenario as it is now), a run
    whose scenario changed only in ground truth is moved to the current version and scored
    against it; a run whose chart changed keeps the version it ran on and is listed in
    `needs_rerun`."""
    evaluated, changed, skipped, refreshed, needs_rerun = 0, [], [], [], []
    for run_id in run_ids:
        run = get_run(session, run_id)
        if run.status != "completed":
            skipped.append(run_id)
            continue
        before = latest_evaluation(session, run_id)
        now = (current or {}).get(run.scenario_id)
        if now is not None and scenario_version(now) != run.scenario_version:
            if same_chart(load_scenario(session, run.scenario_id, run.scenario_version), now):
                run.scenario_version = upsert_scenario(session, now)
                session.add(run)
                session.commit()
                refreshed.append(run_id)
            else:
                needs_rerun.append(run_id)
        after = evaluate_run(session, run_id)
        evaluated += 1
        if before is not None and before.task_success != after.task_success:
            changed.append(run_id)
    return ReevaluationSummary(evaluated, changed, skipped, refreshed, needs_rerun)


# --- Judge results ---------------------------------------------------------------------------


def save_judge_result(session: Session, run_id: int, result: JudgeResult) -> int:
    row = JudgeResultRow(
        run_id=run_id,
        judge_id=result.judge_id,
        scores_json=_dumps(result.scores),
        mean_score=result.mean_score,
        rationale=result.rationale,
        input_tokens=result.usage.input_tokens,
        output_tokens=result.usage.output_tokens,
    )
    session.add(row)
    session.commit()
    assert row.id is not None
    return row.id


def judge_results(session: Session, run_id: int) -> list[JudgeResult]:
    run = get_run(session, run_id)
    rows = session.exec(
        select(JudgeResultRow)
        .where(JudgeResultRow.run_id == run_id)
        .order_by(col(JudgeResultRow.id))
    ).all()
    return [
        JudgeResult(
            judge_id=r.judge_id,
            scenario_id=run.scenario_id,
            agent_id=run.agent_id,
            scores=json.loads(r.scores_json),
            rationale=r.rationale,
            usage=TokenUsage(input_tokens=r.input_tokens, output_tokens=r.output_tokens),
        )
        for r in rows
    ]
