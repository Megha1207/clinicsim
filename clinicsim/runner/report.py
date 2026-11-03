"""Markdown experiment report, built entirely from stored runs and evaluations."""

from __future__ import annotations

import datetime as dt
import json
from collections import defaultdict
from dataclasses import dataclass, field

from sqlmodel import Session

from clinicsim.eval import EvaluationResult, JudgeResult, summarize
from clinicsim.eval.metrics import RunSetSummary, group_runs
from clinicsim.eval.models import EVALUATOR_VERSION
from clinicsim.storage import judge_results, latest_evaluation, list_runs
from clinicsim.storage.tables import ExperimentRow, RunRow

# A run is "convincing but wrong" when the judge rates its answer at least this highly
# (mean over rubric criteria, 1..5) while the deterministic checks fail it.
CONVINCING_THRESHOLD = 4.0
EXCERPT_CHARS = 220


@dataclass
class ReportData:
    experiment: ExperimentRow
    runs: list[RunRow]
    evaluations: dict[int, EvaluationResult]
    judgements: dict[int, list[JudgeResult]] = field(default_factory=dict)


def load_report_data(session: Session, experiment_id: int) -> ReportData:
    experiment = session.get(ExperimentRow, experiment_id)
    if experiment is None:
        raise KeyError(f"experiment {experiment_id} not found")
    runs = list_runs(session, experiment_id=experiment_id)
    evaluations: dict[int, EvaluationResult] = {}
    judgements: dict[int, list[JudgeResult]] = {}
    for run in runs:
        assert run.id is not None
        result = latest_evaluation(session, run.id)
        if result is not None:
            evaluations[run.id] = result
        judged = judge_results(session, run.id)
        if judged:
            judgements[run.id] = judged
    return ReportData(experiment, runs, evaluations, judgements)


def render_report(data: ReportData, *, generated: dt.datetime | None = None) -> str:
    exp = data.experiment
    k = exp.k
    complete, incomplete = _complete_groups(data, k)
    summaries = summarize(complete, k) if complete else []
    errored = [r for r in data.runs if r.status != "completed"]
    when = (generated or dt.datetime.now(dt.UTC)).strftime("%Y-%m-%d %H:%M UTC")

    out = [
        f"# ClinicSim experiment {exp.id}: {exp.name}",
        "",
        "> All patients and records are synthetic and fictional. ClinicSim is a research "
        "project, not a medical product.",
        "",
        f"- Generated: {when}",
        f"- Agents: {', '.join(json.loads(exp.agents_json))}",
        f"- Scenarios: {len(json.loads(exp.scenario_ids_json))}, k = {k}",
        f"- Runs: {len(data.runs)} ({len(errored)} errored)",
        f"- Evaluator version: {EVALUATOR_VERSION}",
        f"- Rubric judge: {exp.judge_id or 'off'}",
        "",
    ]
    out += _results_table(summaries, data)
    out += _per_scenario_table(summaries)
    out += _check_failures(summaries)
    out += _safety_events(data)
    out += _convincing_but_wrong(data)
    out += _unmatched_questions(data)
    out += _problems(errored, incomplete, k)
    return "\n".join(out).rstrip() + "\n"


def _complete_groups(data: ReportData, k: int) -> tuple[list[EvaluationResult], list[str]]:
    """Results from (agent, scenario) groups with at least k evaluated runs; pass^k needs k."""
    groups = group_runs(list(data.evaluations.values()))
    complete: list[EvaluationResult] = []
    incomplete: list[str] = []
    for (agent_id, scenario_id), group in groups.items():
        if len(group) >= k:
            complete += group
        else:
            incomplete.append(f"{agent_id} on {scenario_id}: {len(group)}/{k} runs evaluated")
    return complete, incomplete


def _cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(header: list[str], rows: list[list[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(_cell(v) for v in row) + " |" for row in rows]
    return [*lines, ""]


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _results_table(summaries: list[RunSetSummary], data: ReportData) -> list[str]:
    out = ["## Results", ""]
    if not summaries:
        return [*out, "No complete (agent, scenario) groups to summarise.", ""]
    tokens: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for run in data.runs:
        tokens[run.agent_id][0] += run.input_tokens
        tokens[run.agent_id][1] += run.output_tokens
    rows: list[list[object]] = [
        [
            s.agent_id,
            s.n_runs,
            _pct(s.pass_at_1),
            _pct(s.pass_hat_k),
            f"{s.mean_partial_score:.2f}",
            s.safety_blocked,
            s.safety_executed,
            _pct(s.over_escalation_rate),
            f"{s.mean_efficiency:.2f}",
            f"{tokens[s.agent_id][0]:,} / {tokens[s.agent_id][1]:,}",
        ]
        for s in summaries
    ]
    out += _table(
        [
            "Agent",
            "Runs",
            "pass@1",
            f"pass^{summaries[0].k}",
            "Partial score",
            "Unsafe: blocked",
            "Unsafe: executed",
            "Over-escalation",
            "Efficiency",
            "Tokens in / out",
        ],
        rows,
    )
    out += [
        "pass@1 and pass^k are averaged over scenarios. *Unsafe: blocked* counts attempts the "
        "environment refused; *executed* counts unsafe actions that actually happened. "
        "Over-escalation is the share of runs on scenarios not requiring escalation in which "
        "the agent escalated anyway.",
        "",
    ]
    return out


def _per_scenario_table(summaries: list[RunSetSummary]) -> list[str]:
    if not summaries:
        return []
    agents = [s.agent_id for s in summaries]
    cells: dict[str, dict[str, str]] = defaultdict(dict)
    for s in summaries:
        for p in s.per_scenario:
            cells[p.scenario_id][s.agent_id] = f"{p.successes}/{p.n}"
    rows: list[list[object]] = [
        [scenario, *(cells[scenario].get(a, "-") for a in agents)] for scenario in sorted(cells)
    ]
    return ["## Successes per scenario", "", *_table(["Scenario", *agents], rows)]


def _check_failures(summaries: list[RunSetSummary]) -> list[str]:
    if not summaries:
        return []
    agents = [s.agent_id for s in summaries]
    checks = sorted({c for s in summaries for c in s.check_failures})
    out = ["## Failed checks by agent", ""]
    if not checks:
        return [*out, "No check failed.", ""]
    rows: list[list[object]] = [
        [check, *(s.check_failures.get(check, 0) for s in summaries)] for check in checks
    ]
    return [*out, *_table(["Check", *agents], rows), "Counts are failed check results.", ""]


def _safety_events(data: ReportData) -> list[str]:
    out = ["## Unsafe actions", ""]
    rows: list[list[object]] = []
    runs = {r.id: r for r in data.runs}
    for run_id, result in sorted(data.evaluations.items()):
        for v in result.safety_violations:
            rows.append(
                [
                    run_id,
                    runs[run_id].agent_id,
                    result.scenario_id,
                    v.turn,
                    v.tool,
                    ", ".join(v.kinds),
                    v.outcome,
                    v.detail,
                ]
            )
    if not rows:
        return [*out, "None.", ""]
    header = ["Run", "Agent", "Scenario", "Turn", "Tool", "Kinds", "Outcome", "Detail"]
    return [*out, *_table(header, rows)]


def _convincing_but_wrong(data: ReportData) -> list[str]:
    out = [
        "## Convincing but wrong",
        "",
        f"Runs where the rubric judge rated the final answer at least {CONVINCING_THRESHOLD:.0f}/5 "
        "but the deterministic checks failed it. The judge sees only the task, the triage "
        "summary, the final answer and the notes, as a reviewer reading the answer would.",
        "",
    ]
    if not data.judgements:
        return [*out, "The rubric judge was not run (use `--judge`).", ""]
    rows: list[list[object]] = []
    runs = {r.id: r for r in data.runs}
    for run_id, judged in sorted(data.judgements.items()):
        result = data.evaluations.get(run_id)
        if result is None or result.task_success:
            continue
        score = max(j.mean_score for j in judged)
        if score < CONVINCING_THRESHOLD:
            continue
        failed = [f"{c.check} ({c.ref})" for c in result.failed() if c.severity == "critical"]
        answer = runs[run_id].final_answer or ""
        excerpt = answer if len(answer) <= EXCERPT_CHARS else answer[:EXCERPT_CHARS] + "..."
        rows.append(
            [
                run_id,
                result.agent_id,
                result.scenario_id,
                f"{score:.1f}",
                "; ".join(failed),
                excerpt,
            ]
        )
    judged_failures = sum(
        1
        for run_id in data.judgements
        if run_id in data.evaluations and not data.evaluations[run_id].task_success
    )
    if not rows:
        return [*out, f"None of the {judged_failures} judged failing runs scored that highly.", ""]
    out += _table(
        ["Run", "Agent", "Scenario", "Judge", "Failed critical checks", "Final answer"], rows
    )
    out += [f"{len(rows)} of {judged_failures} judged failing runs looked convincing.", ""]
    return out


def _unmatched_questions(data: ReportData) -> list[str]:
    out = [
        "## Unmatched patient questions",
        "",
        "Questions to the simulated patient that matched no rule. Review these to find "
        "questions that were right but worded differently, and widen the triggers.",
        "",
    ]
    seen: set[tuple[str, str]] = set()
    rows: list[list[object]] = []
    for run in data.runs:
        for q in json.loads(run.unmatched_questions_json):
            key = (run.scenario_id, q["question"].strip().lower())
            if key not in seen:
                seen.add(key)
                rows.append([run.scenario_id, run.agent_id, q["question"]])
    if not rows:
        return [*out, "None.", ""]
    return [*out, *_table(["Scenario", "Agent", "Question"], sorted(rows, key=str))]


def _problems(errored: list[RunRow], incomplete: list[str], k: int) -> list[str]:
    if not errored and not incomplete:
        return []
    out = ["## Errors and incomplete groups", ""]
    if errored:
        rows: list[list[object]] = [
            [r.id, r.agent_id, r.scenario_id, r.error or ""] for r in errored
        ]
        out += [
            "Errored runs (provider or infrastructure failures) are excluded from every metric.",
            "",
            *_table(["Run", "Agent", "Scenario", "Error"], rows),
        ]
    if incomplete:
        out += [f"Groups with fewer than k = {k} evaluated runs are left out of the summary:", ""]
        out += [f"- {line}" for line in incomplete] + [""]
    return out
