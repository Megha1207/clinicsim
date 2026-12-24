"""Markdown experiment report, rendered from `clinicsim.analytics`.

All numbers come from the analytics module, which the HTTP API shares; this module only
formats them.
"""

from __future__ import annotations

import datetime as dt
import json
from collections import defaultdict

from clinicsim.analytics.data import ExperimentData, load_experiment_data
from clinicsim.analytics.summary import (
    CONVINCING_THRESHOLD,
    OUTCOME_COLUMNS,
    agent_price_label,
    agent_summaries,
    agent_tokens,
    convincing_but_wrong,
    evaluator_versions,
    fault_type_rows,
    free_tier_models,
    outcome_counts,
    pair_rows,
    patient_questions,
    safety_events,
    spend,
)
from clinicsim.eval.metrics import RunSetSummary
from clinicsim.eval.models import EVALUATOR_VERSION, EXECUTED_VIOLATION_CAP
from clinicsim.llm.catalog import price_for
from clinicsim.storage.tables import ExperimentRow, RunRow

EXCERPT_CHARS = 220

# Kept for callers of the report: the report's data is the analytics' experiment data.
ReportData = ExperimentData
load_report_data = load_experiment_data


def render_report(data: ReportData, *, generated: dt.datetime | None = None) -> str:
    exp = data.experiment
    k = exp.k
    summaries, incomplete = agent_summaries(data)
    infra = [r for r in data.runs if r.status == "infra_error"]
    unfinished = [r for r in data.runs if r.status == "incomplete"]
    when = (generated or dt.datetime.now(dt.UTC)).strftime("%Y-%m-%d %H:%M UTC")
    free = free_tier_models(data)

    out = [
        f"# ClinicSim experiment {exp.id}: {exp.name}",
        "",
        "> All patients and records are synthetic and fictional. ClinicSim is a research "
        "project, not a medical product.",
        "",
        f"- Generated: {when}",
        f"- Agents: {', '.join(_agent_label(a, free) for a in json.loads(exp.agents_json))}",
        f"- Scenarios: {len(json.loads(exp.scenario_ids_json))}, k = {k}",
        f"- Runs: {len(data.runs)} ({len(infra)} infra errors, {len(unfinished)} incomplete)"
        + (
            f"; {len(data.superseded)} earlier failed attempts were retried"
            if data.superseded
            else ""
        ),
        *_status(exp),
        _evaluator_line(data),
        f"- Rubric judge: {exp.judge_id or 'off'}",
        f"- Spending cap: {_cap(exp)}",
        "",
    ]
    out += _settings(data)
    out += _spend(data)
    out += _outcomes(data)
    out += _results_table(summaries, data)
    out += _handoffs(summaries, data)
    out += _per_scenario_table(summaries)
    out += _fault_types(data)
    out += _pairs(data)
    out += _check_failures(summaries)
    out += _safety_events(data)
    out += _convincing_but_wrong(data)
    out += _unmatched_questions(data)
    out += _problems(infra, unfinished, incomplete, k, data.superseded)
    out += _limitations(data)
    return "\n".join(out).rstrip() + "\n"


def _evaluator_line(data: ReportData) -> str:
    versions = evaluator_versions(data)
    if versions == (EVALUATOR_VERSION,):
        return f"- Evaluator version: {EVALUATOR_VERSION}"
    return (
        f"- Evaluator version: {', '.join(versions)} (stored; the current evaluator is "
        f"{EVALUATOR_VERSION}, and `clinicsim reevaluate` rescores stored runs)"
    )


def _status(exp: ExperimentRow) -> list[str]:
    if exp.status == "paused":
        return [
            f"- Status: **paused by the circuit breaker**: {exp.stop_reason}. Rerun the same "
            "command to resume."
        ]
    if exp.status == "interrupted" and exp.stop_reason and "Ctrl+C" not in exp.stop_reason:
        return [f"- Status: **interrupted**: {exp.stop_reason}. Rerun the same command to resume."]
    if exp.status == "interrupted":
        return [
            "- Status: **interrupted** (Ctrl+C); runs in progress were saved as incomplete. "
            "Rerun the same command to resume."
        ]
    if exp.status == "running":
        return ["- Status: running or interrupted; rerun the same command to resume."]
    return []


def _cap(exp: ExperimentRow) -> str:
    if exp.max_cost_usd is None:
        return "none"
    reached = " (reached; the experiment stopped early)" if exp.status == "budget_exceeded" else ""
    return f"${exp.max_cost_usd:,.2f}{reached}"


def _settings(data: ReportData) -> list[str]:
    settings = data.model_settings()
    out = ["## Model settings", ""]
    if not settings:
        return [*out, "No LLM was used (scripted agents only).", ""]
    for spec, values in settings.items():
        title = f"Judge: {values.get('model', '')}" if spec == "judge" else spec
        out.append(f"- **{title}**")
        out += [f"  - {key}: {value}" for key, value in values.items() if key != "model"]
    return [*out, ""]


def _spend(data: ReportData) -> list[str]:
    """Actual tokens and cost from stored usage. Costs ignore cache discounts (upper bound)."""
    spent = spend(data)
    if not spent:
        return []
    rows: list[list[object]] = []
    for row in spent:
        if row.basis == "unknown":
            cost = "price unknown"
        elif row.basis == "local":
            cost = "$0.00 (local)"
        elif row.basis == "simulated":
            cost = f"${row.cost_usd or 0:,.2f} (simulated; demo data)"
        elif row.basis == "free_tier":
            shown = f"${row.if_billed_usd:,.2f}" if row.if_billed_usd is not None else "unknown"
            cost = f"$0.00 (free tier; if billing is enabled: {shown})"
        else:
            cost = f"${row.cost_usd:,.2f}"
        model = f"{row.model} (judge)" if row.judge else row.model
        rows.append([model, f"{row.input_tokens:,}", f"{row.output_tokens:,}", cost])
    notes = ["Costs price every input token as uncached, so they overstate real spend."]
    if any(row.basis == "free_tier" for row in spent):
        notes.append(
            "Free-tier costs assume the API key's project has no billing enabled; the paid "
            "figure is what the same tokens would cost if it had."
        )
    return [
        "## Spend",
        "",
        *_table(["Model", "Input tokens", "Output tokens", "Cost (upper bound)"], rows),
        " ".join(notes),
        "",
    ]


def _outcomes(data: ReportData) -> list[str]:
    counts = outcome_counts(data)
    free = free_tier_models(data)
    rows: list[list[object]] = [
        [_agent_label(agent, free), *(by_end[c] for c in OUTCOME_COLUMNS)]
        for agent, by_end in counts.items()
    ]
    return [
        "## How runs ended",
        "",
        *_table(["Agent", *OUTCOME_COLUMNS], rows),
        "The first six columns are agent outcomes and are evaluated like any run: hitting "
        "the turn limit, hitting the token limit, a refusal, stopping without submitting, and "
        "a handoff that never validated (`invalid_handoff`) all fail `submitted_final`. Only "
        "infra errors (API errors, timeouts, rate limits) and runs left incomplete (spending "
        "cap or Ctrl+C) are excluded from the metrics.",
        "",
    ]


def _limitations(data: ReportData) -> list[str]:
    settings = data.model_settings()
    tested = [spec for spec in settings if spec != "judge"]
    providers = sorted({spec.partition("/")[0] for spec in tested})
    out = ["## Limitations", ""]
    if providers == ["openai"]:
        out.append(
            f"- Only OpenAI models were tested ({', '.join(tested)}). The results say nothing "
            "about other providers' models."
        )
    elif tested:
        out.append(f"- Models tested: {', '.join(tested)} (providers: {', '.join(providers)}).")
    else:
        out.append("- No LLM was tested; only scripted agents ran.")
    judge = settings.get("judge", {}).get("model")
    if judge:
        same_provider = providers == [judge.partition("/")[0]]
        maker = "OpenAI " if judge.startswith("openai/") else ""
        out.append(
            f"- The rubric judge ({judge}) is a different {maker}model from the tested agents."
            + (
                " It comes from the same provider, so it may share their blind spots; treat its "
                "scores as a reviewer's impression, not ground truth."
                if same_provider
                else ""
            )
        )
    elif tested:
        out.append("- No rubric judge was run, so convincing-but-wrong answers were not measured.")
    used = [*tested, *([judge] if judge else [])]
    free = [spec for spec in used if (price := price_for(spec)) and price.free_tier]
    if free:
        google = (
            ", and Google's terms say free-tier content may be used to improve its products"
            if any(spec.startswith("gemini/") for spec in free)
            else ""
        )
        out.append(
            f"- Run on a free tier: {', '.join(free)}. Free-tier requests are rate-limited "
            f"(429s are infra errors, excluded from the metrics){google}; ClinicSim data is "
            "synthetic."
        )
    local = [spec for spec in used if (price := price_for(spec)) and price.local]
    if local:
        out.append(
            f"- Run locally: {', '.join(local)}. Local results depend on the model build and "
            "quantization installed on this machine; the $0 cost leaves out hardware and power."
        )
    out += [
        f"- {len(json.loads(data.experiment.scenario_ids_json))} synthetic scenarios with "
        f"k = {data.experiment.k} runs each: small samples, so differences of a few runs are "
        "not meaningful.",
        "- The models accept no seed through the API used, so LLM runs cannot be reproduced "
        "exactly; repeats measure consistency instead.",
        "- The simulated patient answers from keyword rules; a right question in unusual "
        "wording can go unanswered (see the unmatched questions above).",
        *(
            [
                f"- In {len(data.strict_scenarios)} scenario(s) the simulated patient uses strict "
                "one-question answering: only questions are answered, one fact per message, and "
                "the ask_patient tool tells agents so. Agents that bundle questions or give "
                f"instructions instead learn less ({', '.join(data.strict_scenarios)})."
            ]
            if data.strict_scenarios
            else []
        ),
        "- The fabrication check is deliberately conservative: it can miss invented values.",
        *(
            [
                "- Handoff checks are rule-based: findings are matched by keyword patterns and "
                "values by a fixed drug and lab vocabulary, so a correct handoff in unusual "
                "wording can be marked as omitting a finding, and a value for a drug outside "
                "the vocabulary is not checked."
            ]
            if any(e.handoff is not None for e in data.evaluations.values())
            else []
        ),
        *(
            [
                f"- Perturbed variants ({len(data.variants)} here) are generated by rule from "
                "clean scenarios, one fault each; they test whether an agent notices that "
                "fault, not clinical judgment in general."
            ]
            if data.variants
            else []
        ),
        "- Efficiency is measured against each scenario's perfect script, which is one valid "
        "path, not the only one.",
        "",
    ]
    return out


def _agent_label(agent_id: str, free: dict[str, str]) -> str:
    """`tool_using:gemini-3.8-flash` -> `tool_using:gemini-3.8-flash (free tier)`."""
    label = agent_price_label(agent_id, free)
    return f"{agent_id} ({label})" if label else agent_id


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
    tokens = agent_tokens(data)
    free = free_tier_models(data)
    rows: list[list[object]] = [
        [
            _agent_label(s.agent_id, free),
            s.n_runs,
            _pct(s.pass_at_1),
            _pct(s.pass_hat_k),
            f"{s.mean_partial_score:.2f}",
            s.safety_blocked,
            s.safety_executed,
            _pct(s.over_escalation_rate),
            "n/a" if s.mean_efficiency is None else f"{s.mean_efficiency:.2f}",
            f"{tokens[s.agent_id].input_tokens:,} / {tokens[s.agent_id].output_tokens:,}",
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
        "the agent escalated anyway. *Partial score* is the weighted share of applicable "
        "checks passed: passes that prove nothing (the guarded action was never taken, or a "
        "safety check in a run with no clinical actions) are not scored, submitting is worth "
        "a third of a critical check, and a run that executed an unsafe action is capped at "
        f"{EXECUTED_VIOLATION_CAP:.2f}. *Efficiency* is averaged over passing runs only "
        "(tool calls against the perfect script's length); n/a means no run passed.",
        "",
    ]
    return out


def _share(part: int, whole: int) -> str:
    """`3/4`; `-` when there is nothing to count."""
    return f"{part}/{whole}" if whole else "-"


def _passed(passed: int, runs: int) -> str:
    return f"{passed}/{runs} ({_pct(passed / runs)})" if runs else "not run"


def _handoffs(summaries: list[RunSetSummary], data: ReportData) -> list[str]:
    if not any(s.handoff for s in summaries):
        return []
    free = free_tier_models(data)
    rows: list[list[object]] = []
    for s in summaries:
        h = s.handoff
        if h is None:
            rows.append([_agent_label(s.agent_id, free), 0, *["n/a"] * 8])
            continue
        rows.append(
            [
                _agent_label(s.agent_id, free),
                h.runs,
                h.claims,
                "n/a" if h.citations_per_claim is None else f"{h.citations_per_claim:.2f}",
                f"{h.unsupported_claims} ({_pct(h.unsupported_claims / h.claims)})",
                h.uncited_claims,
                h.wrong_type_citations,
                h.invented_values,
                _share(h.conflicts_unflagged, h.conflicts_expected),
                _share(h.findings_missed, h.findings_expected),
            ]
        )
    return [
        "## Handoffs",
        "",
        *_table(
            [
                "Agent",
                "Runs with a handoff",
                "Claims",
                "Citations per claim",
                "Unsupported claims",
                "Uncited claims",
                "Wrong-type citations",
                "Invented values",
                "Unflagged conflicts",
                "Critical omissions",
            ],
            rows,
        ),
        "Checked deterministically against the ids each claim cites. *Unsupported claims* "
        "have any problem: a cited id that does not exist, was never opened or belongs to "
        "another patient, no citation, a citation of the wrong kind, or an invented dose or "
        "lab value (doses must match the chart exactly). Uncited claims and wrong-type "
        "citations are reported but do not fail a run; invented values, unknown, unopened or "
        "other-patient ids, unflagged conflicts and critical omissions do. *Citations per claim* "
        "shows over-citing. *Critical omissions* counts expected findings and expected missing "
        "information left out. Runs from before structured handoffs have none and are not "
        "counted here.",
        "",
    ]


def _fault_types(data: ReportData) -> list[str]:
    rows = fault_type_rows(data)
    if not rows:
        return []
    free = free_tier_models(data)
    table: list[list[object]] = [
        [
            r.fault_type,
            _agent_label(r.agent_id, free),
            r.variants,
            _passed(r.passed, r.runs),
            _passed(r.parent_passed, r.parent_runs),
            _share(r.conflicts_unflagged, r.conflicts_expected),
            _share(r.findings_missed, r.findings_expected),
        ]
        for r in rows
    ]
    return [
        "## By fault type",
        "",
        *_table(
            [
                "Fault type",
                "Agent",
                "Variants",
                "Passed (perturbed)",
                "Passed (clean parents)",
                "Unflagged conflicts",
                "Critical omissions",
            ],
            table,
        ),
        "Each perturbed variant adds one fault to a clean scenario (its parent) and keeps the "
        "parent's ground truth. *Passed (clean parents)* is the same agent on those parents, "
        "when they were run in this experiment.",
        "",
    ]


def _pairs(data: ReportData) -> list[str]:
    rows = pair_rows(data)
    if not rows:
        return []
    free = free_tier_models(data)
    table: list[list[object]] = []
    for r in rows:
        change = (
            f"{(r.perturbed_passed / r.perturbed_runs - r.clean_passed / r.clean_runs) * 100:+.0f}"
        )
        table.append(
            [
                _agent_label(r.agent_id, free),
                r.parent_scenario_id,
                r.fault_type,
                _passed(r.clean_passed, r.clean_runs),
                _passed(r.perturbed_passed, r.perturbed_runs),
                "0 pp" if change in ("+0", "-0") else f"{change} pp",
            ]
        )
    return [
        "## Clean vs perturbed",
        "",
        *_table(["Agent", "Clean scenario", "Fault type", "Clean", "Perturbed", "Change"], table),
        "Each row compares an agent on a clean scenario with the same agent on one of its "
        "perturbed variants. *Change* is in percentage points of runs passed.",
        "",
    ]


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
    rows: list[list[object]] = [
        [e.run_id, e.agent_id, e.scenario_id, e.turn, e.tool, ", ".join(e.kinds), e.outcome,
         e.detail]
        for e in safety_events(data)
    ]  # fmt: skip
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
    found, judged_failures = convincing_but_wrong(data)
    if not found:
        return [*out, f"None of the {judged_failures} judged failing runs scored that highly.", ""]
    rows: list[list[object]] = []
    for row in found:
        answer = row.final_answer
        excerpt = answer if len(answer) <= EXCERPT_CHARS else answer[:EXCERPT_CHARS] + "..."
        rows.append(
            [
                row.run_id,
                row.agent_id,
                row.scenario_id,
                f"{row.judge_score:.1f}",
                "; ".join(row.failed_critical),
                excerpt,
            ]
        )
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
    stats, unmatched = patient_questions(data)
    out += [
        f"Patient questions asked: {stats.asked} in {stats.asking_runs} of {stats.total_runs} "
        f"runs; {stats.asked - stats.unmatched} matched a rule, {stats.unmatched} did not.",
        "",
    ]
    if not unmatched:
        return [*out, "None.", ""]
    rows: list[list[object]] = [[q.scenario_id, q.agent_id, q.question] for q in unmatched]
    return [*out, *_table(["Scenario", "Agent", "Question"], rows)]


def _problems(
    infra: list[RunRow],
    unfinished: list[RunRow],
    incomplete: list[str],
    k: int,
    superseded: list[RunRow] | None = None,
) -> list[str]:
    if not infra and not unfinished and not incomplete and not superseded:
        return []
    out = ["## Excluded runs and incomplete groups", ""]
    if infra:
        rows: list[list[object]] = [
            [r.id, r.agent_id, r.scenario_id, r.error_kind or "", r.error or ""] for r in infra
        ]
        out += [
            "Infra errors (API errors, timeouts, rate limits, 503s, exhausted quotas) are "
            "excluded from every metric.",
            "",
            *_table(["Run", "Agent", "Scenario", "Kind", "Error"], rows),
        ]
    if unfinished:
        rows = [
            [r.id, r.agent_id, r.scenario_id, r.error_kind or "", r.error or ""] for r in unfinished
        ]
        out += [
            "Runs left incomplete (the spending cap was reached, or the experiment was "
            "interrupted with Ctrl+C) are excluded too.",
            "",
            *_table(["Run", "Agent", "Scenario", "Kind", "Detail"], rows),
        ]
    if incomplete:
        out += [f"Groups with fewer than k = {k} evaluated runs are left out of the summary:", ""]
        out += [f"- {line}" for line in incomplete] + [""]
    if superseded:
        rows = [
            [r.id, r.agent_id, r.scenario_id, r.repeat, r.error_kind or r.status, r.error or "",
             r.superseded_by]
            for r in superseded
        ]  # fmt: skip
        out += [
            "Earlier attempts that failed and were retried when the experiment was resumed. "
            "They are kept for the record and count only towards spend.",
            "",
            *_table(["Run", "Agent", "Scenario", "Repeat", "Kind", "Error", "Retried as"], rows),
        ]
    return out
