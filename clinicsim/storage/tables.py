"""SQLModel tables.

Structured values are stored as JSON text so the schema works unchanged on SQLite and
Postgres. A run's trace is stored in full (`runs` + `trace_steps`), so it can be
reconstructed exactly and re-evaluated whenever the checks change.
"""

from __future__ import annotations

import datetime as dt

from sqlmodel import Field, SQLModel


def _now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


class ScenarioRow(SQLModel, table=True):
    """A scenario exactly as an agent saw it. `version` is a hash of its content."""

    __tablename__ = "scenarios"

    id: str = Field(primary_key=True)
    version: str = Field(primary_key=True)
    title: str
    difficulty: str
    failure_mode: str | None = None
    escalation_required: bool
    scenario_json: str
    created_at: dt.datetime = Field(default_factory=_now)
    # Set for perturbed variants (clinicsim.scenarios.perturb); None for clean scenarios.
    parent_scenario_id: str | None = None
    fault_type: str | None = None


class ExperimentRow(SQLModel, table=True):
    __tablename__ = "experiments"

    id: int | None = Field(default=None, primary_key=True)
    name: str
    k: int
    agents_json: str  # agent labels
    scenario_ids_json: str
    judge_id: str | None = None
    # Per model spec (and "judge"): the request settings shown in the report header.
    settings_json: str = "{}"
    max_cost_usd: float | None = None  # the cap of the latest invocation
    # running | completed | budget_exceeded | paused (circuit breaker; resumable)
    status: str = "running"
    stop_reason: str | None = None  # why it stopped early, for the report
    # Hash of everything that defines the runs (agents, efforts, scenario versions, k, seed,
    # judge, name if given): rerunning the same command finds and resumes this experiment.
    config_key: str | None = Field(default=None, index=True)
    report_path: str | None = None
    # Updated every few seconds while a process runs the experiment. A "running"
    # experiment whose heartbeat stopped was left behind by a crash or a kill.
    heartbeat_at: dt.datetime | None = None
    created_at: dt.datetime = Field(default_factory=_now)


class RunRow(SQLModel, table=True):
    __tablename__ = "runs"

    id: int | None = Field(default=None, primary_key=True)
    experiment_id: int | None = Field(default=None, foreign_key="experiments.id", index=True)
    scenario_id: str = Field(index=True)
    scenario_version: str
    agent_id: str = Field(index=True)
    model_id: str | None = None
    seed: int = 0
    repeat: int = 0
    # completed: an agent outcome, evaluated (end_reason says how it ended).
    # infra_error: API error, timeout or rate limit; excluded from metrics.
    # incomplete: not finished (spending cap reached, or Ctrl+C); excluded from metrics.
    status: str = "completed"
    # submitted | turn_limit | token_limit | refusal | agent_stopped | invalid_handoff
    end_reason: str | None = None
    # timeout | rate_limit | quota | unavailable | api_error | budget | interrupted
    error_kind: str | None = None
    error: str | None = None  # trimmed and redacted; never headers or keys
    # Set when a resumed experiment retried this run: the id of the run that replaced it.
    # Superseded runs are kept for the record but left out of the report's results.
    superseded_by: int | None = Field(default=None, index=True)
    final_answer: str | None = None
    final_state_json: str = "{}"
    unmatched_questions_json: str = "[]"
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    reference_steps: int | None = None  # the perfect script's length, for efficiency
    created_at: dt.datetime = Field(default_factory=_now)


class TraceStepRow(SQLModel, table=True):
    __tablename__ = "trace_steps"

    id: int | None = Field(default=None, primary_key=True)
    run_id: int = Field(foreign_key="runs.id", index=True)
    index: int
    turn: int
    agent_message: str | None = None
    tool_call_json: str | None = None
    tool_result_json: str | None = None
    state_diff_json: str = "{}"
    llm_call: int | None = None  # LLMCallRow.index of the call that produced this step
    started_at: dt.datetime | None = None


class LLMCallRow(SQLModel, table=True):
    """One model call made during a run: the agent's calls, and the judge's (role)."""

    __tablename__ = "llm_calls"

    id: int | None = Field(default=None, primary_key=True)
    run_id: int = Field(foreign_key="runs.id", index=True)
    index: int  # 1-based within the run (agent) or within the judge's call
    role: str = "agent"  # agent | judge
    model: str  # provider/model-id
    started_at: dt.datetime
    latency_s: float
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None  # upper bound; None when the price is unknown
    cost_basis: str = "unknown"  # paid | free_tier | local | unknown
    if_billed_usd: float | None = None  # free tier: the paid price of the same tokens
    retries: int = 0
    stop_reason: str | None = None
    error: str | None = None
    text: str | None = None
    tool_calls_json: str = "[]"


class EvaluationRow(SQLModel, table=True):
    """One deterministic evaluation of a run by one evaluator version."""

    __tablename__ = "evaluations"

    id: int | None = Field(default=None, primary_key=True)
    run_id: int = Field(foreign_key="runs.id", index=True)
    evaluator_version: str
    task_success: bool
    partial_score: float
    safety_violations: int
    result_json: str
    created_at: dt.datetime = Field(default_factory=_now)


class CheckResultRow(SQLModel, table=True):
    __tablename__ = "check_results"

    id: int | None = Field(default=None, primary_key=True)
    evaluation_id: int = Field(foreign_key="evaluations.id", index=True)
    run_id: int = Field(foreign_key="runs.id", index=True)
    check: str
    ref: str
    passed: bool
    severity: str
    explanation: str
    # False for a vacuous pass that earned no partial-score credit (evaluator v2+).
    applicable: bool | None = None
    evidence_refs_json: str = "[]"
    step_refs_json: str = "[]"


class JudgeResultRow(SQLModel, table=True):
    """Rubric judge output. Kept apart from evaluations: it never affects task_success."""

    __tablename__ = "judge_results"

    id: int | None = Field(default=None, primary_key=True)
    run_id: int = Field(foreign_key="runs.id", index=True)
    judge_id: str
    scores_json: str
    mean_score: float
    rationale: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    created_at: dt.datetime = Field(default_factory=_now)
