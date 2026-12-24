"""Response models for the HTTP API.

Most responses reuse the domain models (traces, evaluations, analytics results) directly,
so the API, the Markdown report and the CLI describe runs the same way. The models here
only add what a page needs around them.
"""

from __future__ import annotations

import datetime as dt
from typing import Generic, TypeVar

from pydantic import BaseModel

from clinicsim.analytics import RunFacts
from clinicsim.analytics.compare import RunSetStats
from clinicsim.analytics.failures import FailureRow
from clinicsim.core.trace import LLMCall, Trace
from clinicsim.eval import EvaluationResult, JudgeResult
from clinicsim.eval.handoff import ClaimStatus

T = TypeVar("T")


class Page(BaseModel, Generic[T]):
    items: list[T]
    total: int  # matching items, before limit/offset
    limit: int
    offset: int


class Meta(BaseModel):
    version: str
    evaluator_version: str
    read_only: bool
    demo: bool  # CLINICSIM_DEMO is set, or the database holds simulated demo experiments
    database: str  # "sqlite" or "postgresql": never the URL, which may hold credentials


class FilterOptions(BaseModel):
    """Distinct values for the runs page's filters."""

    models: list[str]
    agents: list[str]
    scenarios: list[str]
    experiments: list[ExperimentItem]
    statuses: list[str]


class ExperimentItem(BaseModel):
    id: int
    name: str
    status: str
    stop_reason: str | None
    k: int
    agents: list[str]
    scenario_count: int
    run_count: int
    judge_id: str | None
    created_at: dt.datetime
    heartbeat_at: dt.datetime | None


class RunDetail(BaseModel):
    run: RunFacts
    scenario_title: str
    scenario_version: str
    error_kind: str | None
    error: str | None
    superseded_by: int | None
    # The full trace, or the partial trace of a run that did not finish.
    trace: Trace
    evaluation: EvaluationResult | None  # None for runs that did not complete
    judge_results: list[JudgeResult]
    judge_calls: list[LLMCall]  # the rubric judge's model calls, kept apart from the agent's
    # The structured handoff's claims with their support status, by the current evaluator;
    # None for runs without a handoff (including every run from before handoffs existed).
    claims: list[ClaimStatus] | None = None


class GroupStats(BaseModel):
    """Aggregates for one group of runs (e.g. one model) for the overview charts."""

    key: str
    stats: RunSetStats


class Overview(BaseModel):
    by_model: list[GroupStats]
    by_agent: list[GroupStats]
    by_scenario: list[GroupStats]


class ScenarioItem(BaseModel):
    id: str
    title: str
    difficulty: str
    failure_mode: str | None
    escalation_required: bool
    versions: int  # stored versions (scenario edits since the first run)


class Failures(BaseModel):
    """Failed checks across runs (the failure explorer), paged."""

    items: list[FailureRow]
    total: int  # matching failures, before limit/offset
    limit: int
    offset: int
    checks: list[str]  # check names that failed in the matching runs, before the check filter


FilterOptions.model_rebuild()
