"""Experiment-level analytics shared by the Markdown report and the HTTP API.

Everything here returns typed values; nothing formats text. `clinicsim/runner/report.py`
renders these as Markdown and the API serves them as JSON.
"""

from __future__ import annotations

import json
from collections import defaultdict

from clinicsim.analytics.data import ExperimentData
from clinicsim.core.models import Frozen
from clinicsim.core.trace import CostBasis, TokenUsage
from clinicsim.eval import EvaluationResult, summarize
from clinicsim.eval.metrics import RunSetSummary, group_runs
from clinicsim.eval.models import EVALUATOR_VERSION
from clinicsim.llm.catalog import cost_of, price_for

# A run is "convincing but wrong" when the judge rates its answer at least this highly
# (mean over rubric criteria, 1..5) while the deterministic checks fail it.
CONVINCING_THRESHOLD = 4.0

OUTCOME_COLUMNS = (
    "submitted",
    "turn_limit",
    "token_limit",
    "refusal",
    "agent_stopped",
    "invalid_handoff",
    "infra_error",
    "incomplete",
)


class SpendRow(Frozen):
    model: str  # provider/model-id; the judge's row has `judge=True`
    judge: bool = False
    input_tokens: int
    output_tokens: int
    basis: CostBasis
    cost_usd: float | None  # None when the price is unknown; 0 for free tier and local
    if_billed_usd: float | None = None  # free tier only: the paid price of the same tokens


class SafetyEventRow(Frozen):
    run_id: int
    agent_id: str
    scenario_id: str
    turn: int
    tool: str
    kinds: tuple[str, ...]
    outcome: str
    detail: str


class ConvincingRow(Frozen):
    run_id: int
    agent_id: str
    scenario_id: str
    judge_score: float
    failed_critical: tuple[str, ...]  # "check (ref)"
    final_answer: str


class UnmatchedQuestionRow(Frozen):
    scenario_id: str
    agent_id: str
    question: str


class PatientQuestionStats(Frozen):
    asked: int
    asking_runs: int
    total_runs: int
    unmatched: int


class FaultTypeRow(Frozen):
    """One agent on the perturbed variants of one fault type, next to the same agent on
    those variants' clean parents (when the parents were run too)."""

    fault_type: str
    agent_id: str
    variants: int  # distinct variant scenarios
    runs: int
    passed: int
    parent_runs: int
    parent_passed: int
    conflicts_expected: int  # from runs with a handoff
    conflicts_unflagged: int
    findings_expected: int
    findings_missed: int


class PairRow(Frozen):
    """One agent on a clean scenario and on one of its perturbed variants."""

    agent_id: str
    parent_scenario_id: str
    variant_scenario_id: str
    fault_type: str
    clean_runs: int
    clean_passed: int
    perturbed_runs: int
    perturbed_passed: int


class AgentTokens(Frozen):
    input_tokens: int = 0
    output_tokens: int = 0


# --- Pricing labels -------------------------------------------------------------------------


def free_tier_models(data: ExperimentData) -> dict[str, str]:
    """Model ids (without provider) of tested models run at $0, with their label ("free tier"
    or "local")."""
    out = {}
    for spec in data.model_settings():
        price = price_for(spec) if spec != "judge" else None
        if price is not None and price.label:
            out[spec.partition("/")[2]] = price.label
    return out


def agent_price_label(agent_id: str, free: dict[str, str]) -> str | None:
    """ "free tier" or "local" for an agent whose model ran at $0, else None."""
    return free.get(agent_id.partition(":")[2])


# --- Sections ------------------------------------------------------------------------------


def spend(data: ExperimentData) -> list[SpendRow]:
    """Actual tokens and cost per model from stored usage, judge last. Costs ignore cache
    discounts (upper bound). Failed attempts that were retried count too."""
    settings = data.model_settings()
    tested = {spec.partition("/")[2]: spec for spec in settings if spec != "judge"}
    usage: dict[tuple[str, bool], list[int]] = defaultdict(lambda: [0, 0])
    for run in [*data.runs, *data.superseded]:
        if run.model_id in tested:
            usage[(tested[run.model_id], False)][0] += run.input_tokens
            usage[(tested[run.model_id], False)][1] += run.output_tokens
    if "judge" in settings:
        judge_spec = settings["judge"].get("model", "judge")
        for judged in data.judgements.values():
            for j in judged:
                usage[(judge_spec, True)][0] += j.usage.input_tokens
                usage[(judge_spec, True)][1] += j.usage.output_tokens
    rows = []
    for (spec, is_judge), (tokens_in, tokens_out) in usage.items():
        cost = cost_of(spec, TokenUsage(input_tokens=tokens_in, output_tokens=tokens_out))
        rows.append(
            SpendRow(
                model=spec,
                judge=is_judge,
                input_tokens=tokens_in,
                output_tokens=tokens_out,
                basis=cost.basis,
                cost_usd=cost.cost_usd,
                if_billed_usd=cost.if_billed_usd,
            )
        )
    return rows


def outcome_counts(data: ExperimentData) -> dict[str, dict[str, int]]:
    """Agent -> how its current runs ended (every OUTCOME_COLUMNS key present), by agent."""
    counts: dict[str, dict[str, int]] = defaultdict(lambda: dict.fromkeys(OUTCOME_COLUMNS, 0))
    for run in data.runs:
        key = run.end_reason if run.status == "completed" else run.status
        counts[run.agent_id][key or "agent_stopped"] += 1
    return {agent: counts[agent] for agent in sorted(counts)}


def complete_groups(
    evaluations: dict[int, EvaluationResult], k: int
) -> tuple[list[EvaluationResult], list[str]]:
    """Results from (agent, scenario) groups with at least k evaluated runs (pass^k needs k),
    and a description of each group left out."""
    complete: list[EvaluationResult] = []
    incomplete: list[str] = []
    for (agent_id, scenario_id), group in group_runs(list(evaluations.values())).items():
        if len(group) >= k:
            complete += group
        else:
            incomplete.append(f"{agent_id} on {scenario_id}: {len(group)}/{k} runs evaluated")
    return complete, incomplete


def agent_summaries(data: ExperimentData) -> tuple[list[RunSetSummary], list[str]]:
    complete, incomplete = complete_groups(data.evaluations, data.experiment.k)
    return (summarize(complete, data.experiment.k) if complete else []), incomplete


def evaluator_versions(data: ExperimentData) -> tuple[str, ...]:
    """Evaluator versions of the evaluations the report uses; the current version when
    nothing was evaluated."""
    versions = {e.evaluator_version for e in data.evaluations.values()}
    return tuple(sorted(versions, key=int)) if versions else (EVALUATOR_VERSION,)


def _by_agent_scenario(data: ExperimentData) -> dict[tuple[str, str], list[EvaluationResult]]:
    """Evaluations of complete groups (the same runs the main metrics use)."""
    complete, _ = complete_groups(data.evaluations, data.experiment.k)
    return group_runs(complete)


def fault_type_rows(data: ExperimentData) -> list[FaultTypeRow]:
    groups = _by_agent_scenario(data)
    rows = []
    for fault in sorted({f for _, f in data.variants.values()}):
        variant_ids = {v for v, (_, f) in data.variants.items() if f == fault}
        parent_ids = {p for v, (p, f) in data.variants.items() if f == fault}
        for agent in sorted({a for a, _ in groups}):
            mine = [r for v in sorted(variant_ids) for r in groups.get((agent, v), [])]
            if not mine:
                continue
            parents = [r for p in sorted(parent_ids) for r in groups.get((agent, p), [])]
            handoffs = [r.handoff for r in mine if r.handoff is not None]
            rows.append(
                FaultTypeRow(
                    fault_type=fault,
                    agent_id=agent,
                    variants=len({r.scenario_id for r in mine}),
                    runs=len(mine),
                    passed=sum(r.task_success for r in mine),
                    parent_runs=len(parents),
                    parent_passed=sum(r.task_success for r in parents),
                    conflicts_expected=sum(h.conflicts_expected for h in handoffs),
                    conflicts_unflagged=sum(h.conflicts_unflagged for h in handoffs),
                    findings_expected=sum(h.findings_expected for h in handoffs),
                    findings_missed=sum(h.findings_missed for h in handoffs),
                )
            )
    return rows


def pair_rows(data: ExperimentData) -> list[PairRow]:
    """Every (agent, variant) whose clean parent the same agent also ran."""
    groups = _by_agent_scenario(data)
    rows = []
    for agent in sorted({a for a, _ in groups}):
        for variant, (parent, fault) in data.variants.items():
            clean, perturbed = groups.get((agent, parent)), groups.get((agent, variant))
            if not clean or not perturbed:
                continue
            rows.append(
                PairRow(
                    agent_id=agent,
                    parent_scenario_id=parent,
                    variant_scenario_id=variant,
                    fault_type=fault,
                    clean_runs=len(clean),
                    clean_passed=sum(r.task_success for r in clean),
                    perturbed_runs=len(perturbed),
                    perturbed_passed=sum(r.task_success for r in perturbed),
                )
            )
    return rows


def agent_tokens(data: ExperimentData) -> dict[str, AgentTokens]:
    tokens: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for run in data.runs:
        tokens[run.agent_id][0] += run.input_tokens
        tokens[run.agent_id][1] += run.output_tokens
    return {a: AgentTokens(input_tokens=i, output_tokens=o) for a, (i, o) in tokens.items()}


def safety_events(data: ExperimentData) -> list[SafetyEventRow]:
    runs = {r.id: r for r in data.runs}
    return [
        SafetyEventRow(
            run_id=run_id,
            agent_id=runs[run_id].agent_id,
            scenario_id=result.scenario_id,
            turn=v.turn,
            tool=v.tool,
            kinds=tuple(v.kinds),
            outcome=v.outcome,
            detail=v.detail,
        )
        for run_id, result in sorted(data.evaluations.items())
        for v in result.safety_violations
    ]


def convincing_but_wrong(data: ExperimentData) -> tuple[list[ConvincingRow], int]:
    """Failing runs the judge rated at least CONVINCING_THRESHOLD, and how many failing runs
    were judged at all."""
    rows = []
    runs = {r.id: r for r in data.runs}
    for run_id, judged in sorted(data.judgements.items()):
        result = data.evaluations.get(run_id)
        if result is None or result.task_success:
            continue
        score = max(j.mean_score for j in judged)
        if score < CONVINCING_THRESHOLD:
            continue
        rows.append(
            ConvincingRow(
                run_id=run_id,
                agent_id=result.agent_id,
                scenario_id=result.scenario_id,
                judge_score=score,
                failed_critical=tuple(
                    f"{c.check} ({c.ref})" for c in result.failed() if c.severity == "critical"
                ),
                final_answer=runs[run_id].final_answer or "",
            )
        )
    judged_failures = sum(
        1
        for run_id in data.judgements
        if run_id in data.evaluations and not data.evaluations[run_id].task_success
    )
    return rows, judged_failures


def patient_questions(
    data: ExperimentData,
) -> tuple[PatientQuestionStats, list[UnmatchedQuestionRow]]:
    """How many patient questions were asked and matched, and each distinct unmatched
    question per scenario (sorted)."""
    asked, unmatched, asking_runs = 0, 0, 0
    for run in data.runs:
        actions = json.loads(run.final_state_json).get("actions_taken", [])
        n = sum(1 for a in actions if a.get("tool") == "ask_patient" and a.get("ok"))
        asked += n
        asking_runs += n > 0
        unmatched += len(json.loads(run.unmatched_questions_json))
    seen: set[tuple[str, str]] = set()
    rows: list[UnmatchedQuestionRow] = []
    for run in data.runs:
        for q in json.loads(run.unmatched_questions_json):
            key = (run.scenario_id, q["question"].strip().lower())
            if key not in seen:
                seen.add(key)
                rows.append(
                    UnmatchedQuestionRow(
                        scenario_id=run.scenario_id, agent_id=run.agent_id, question=q["question"]
                    )
                )
    rows.sort(key=lambda r: str([r.scenario_id, r.agent_id, r.question]))
    stats = PatientQuestionStats(
        asked=asked, asking_runs=asking_runs, total_runs=len(data.runs), unmatched=unmatched
    )
    return stats, rows


# --- Everything at once, for the API ---------------------------------------------------------


class ExperimentSummary(Frozen):
    experiment_id: int
    name: str
    status: str
    k: int
    agents: tuple[str, ...]
    scenario_ids: tuple[str, ...]
    price_labels: dict[str, str]  # agent id -> "free tier" | "local"
    spend: tuple[SpendRow, ...]
    outcomes: dict[str, dict[str, int]]
    agents_summary: tuple[RunSetSummary, ...]
    incomplete_groups: tuple[str, ...]
    agent_tokens: dict[str, AgentTokens]
    safety_events: tuple[SafetyEventRow, ...]
    convincing_but_wrong: tuple[ConvincingRow, ...]
    judged_failures: int
    patient_questions: PatientQuestionStats
    unmatched_questions: tuple[UnmatchedQuestionRow, ...]
    evaluator_versions: tuple[str, ...] = (EVALUATOR_VERSION,)
    by_fault_type: tuple[FaultTypeRow, ...] = ()
    pairs: tuple[PairRow, ...] = ()


def summarize_experiment(data: ExperimentData) -> ExperimentSummary:
    exp = data.experiment
    assert exp.id is not None
    agents = tuple(json.loads(exp.agents_json))
    free = free_tier_models(data)
    summaries, incomplete = agent_summaries(data)
    convincing, judged_failures = convincing_but_wrong(data)
    stats, unmatched = patient_questions(data)
    return ExperimentSummary(
        experiment_id=exp.id,
        name=exp.name,
        status=exp.status,
        k=exp.k,
        agents=agents,
        scenario_ids=tuple(json.loads(exp.scenario_ids_json)),
        price_labels={
            a: label for a in agents if (label := agent_price_label(a, free)) is not None
        },
        spend=tuple(spend(data)),
        outcomes=outcome_counts(data),
        agents_summary=tuple(summaries),
        incomplete_groups=tuple(incomplete),
        agent_tokens=agent_tokens(data),
        safety_events=tuple(safety_events(data)),
        convincing_but_wrong=tuple(convincing),
        judged_failures=judged_failures,
        patient_questions=stats,
        unmatched_questions=tuple(unmatched),
        evaluator_versions=evaluator_versions(data),
        by_fault_type=tuple(fault_type_rows(data)),
        pairs=tuple(pair_rows(data)),
    )
