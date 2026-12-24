"""Analytics shared by the report and the API: experiment summary, run facts, comparison,
regressions."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlmodel import Session

from clinicsim.analytics import load_experiment_data, load_run_facts, summarize_experiment
from clinicsim.analytics.compare import compare, regressions, stats
from clinicsim.analytics.data import RunFacts
from clinicsim.storage import make_engine
from tests.report_fixture import build_experiment


@pytest.fixture(scope="module")
def stored(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Session, int]]:
    path: Path = tmp_path_factory.mktemp("analytics") / "a.db"
    with Session(make_engine(f"sqlite:///{path}")) as session:
        yield session, build_experiment(session)


# --- Experiment summary ---------------------------------------------------------------------


def test_spend_rows_carry_their_cost_basis(stored: tuple[Session, int]) -> None:
    session, experiment_id = stored
    summary = summarize_experiment(load_experiment_data(session, experiment_id))
    spend = {(row.model, row.judge): row for row in summary.spend}
    paid = spend[("openai/gpt-5.5", False)]
    assert paid.basis == "paid" and paid.cost_usd is not None and paid.cost_usd > 0
    free = spend[("gemini/gemini-3.8-flash", False)]
    assert free.basis == "free_tier" and free.cost_usd == 0.0
    assert free.if_billed_usd is not None and free.if_billed_usd > 0
    assert spend[("ollama/qwen3:8b", False)].basis == "local"
    unknown = spend[("acme/mystery-1", False)]
    assert unknown.basis == "unknown" and unknown.cost_usd is None
    judge = spend[("groq/openai/gpt-oss-120b", True)]
    assert (judge.input_tokens, judge.output_tokens) == (4_800, 720)


def test_summary_matches_what_the_report_shows(stored: tuple[Session, int]) -> None:
    session, experiment_id = stored
    summary = summarize_experiment(load_experiment_data(session, experiment_id))
    assert summary.price_labels == {
        "tool_using:gemini-3.8-flash": "free tier",
        "checklist:qwen3:8b": "local",
    }
    assert summary.outcomes["tool_using:mystery-1"]["infra_error"] == 1
    assert summary.outcomes["tool_using:gpt-5.5"]["incomplete"] == 1
    assert summary.incomplete_groups == (
        "tool_using:mystery-1 on must-escalate: 1/2 runs evaluated",
    )
    by_agent = {s.agent_id: s for s in summary.agents_summary}
    assert by_agent["tool_using:gpt-5.5"].pass_at_1 == 1.0
    assert by_agent["tool_using:gemini-3.8-flash"].pass_at_1 == 0.5
    assert len(summary.safety_events) == 4
    assert len(summary.convincing_but_wrong) == 3 and summary.judged_failures == 3
    assert summary.patient_questions.asked == 10


def test_the_summary_serializes_to_json(stored: tuple[Session, int]) -> None:
    session, experiment_id = stored
    summary = summarize_experiment(load_experiment_data(session, experiment_id))
    assert '"basis":"free_tier"' in summary.model_dump_json()


# --- Run facts ----------------------------------------------------------------------------------


def test_run_facts_cover_current_runs_with_costs(stored: tuple[Session, int]) -> None:
    session, experiment_id = stored
    facts = load_run_facts(session, experiment_ids=[experiment_id])
    assert len(facts) == 25  # the superseded attempt is left out
    assert (
        len(load_run_facts(session, experiment_ids=[experiment_id], include_superseded=True)) == 26
    )
    by_model = {f.model_spec for f in facts}
    assert by_model == {
        "openai/gpt-5.5",
        "gemini/gemini-3.8-flash",
        "ollama/qwen3:8b",
        "acme/mystery-1",
    }
    for f in facts:
        if f.model_spec == "openai/gpt-5.5" and f.status == "completed":
            assert f.cost_usd is not None and f.cost_usd > 0
        if f.model_spec in ("gemini/gemini-3.8-flash", "ollama/qwen3:8b"):
            assert f.cost_usd == 0.0
        if f.model_spec == "acme/mystery-1":
            assert f.cost_usd is None
        assert f.evaluated == (f.status == "completed")


def test_run_facts_select_by_run_id(stored: tuple[Session, int]) -> None:
    session, _ = stored
    [fact] = load_run_facts(session, run_ids=[1])
    assert fact.run_id == 1 and fact.task_success is True


# --- Comparison --------------------------------------------------------------------------------


def test_compare_two_models_on_shared_scenarios(stored: tuple[Session, int]) -> None:
    session, experiment_id = stored
    facts = load_run_facts(session, experiment_ids=[experiment_id])
    gpt = [f for f in facts if f.model_spec == "openai/gpt-5.5"]
    gemini = [f for f in facts if f.model_spec == "gemini/gemini-3.8-flash"]
    result = compare(gpt, gemini, a_label="gpt-5.5", b_label="gemini")
    winners = {row.scenario_id: row.winner for row in result.scenarios}
    assert winners == {"allergy-in-notes": "a", "easy-control": "a", "must-escalate": "tie"}
    assert result.a.pass_rate == 1.0 and result.b.pass_rate == 0.5
    assert result.a.excluded == 1  # the run cut off by the spending cap
    assert result.only_a == () and result.only_b == ()


def test_compare_leaves_unshared_scenarios_out_of_the_totals(stored: tuple[Session, int]) -> None:
    session, experiment_id = stored
    facts = load_run_facts(session, experiment_ids=[experiment_id])
    gpt = [f for f in facts if f.model_spec == "openai/gpt-5.5"]
    gemini = [f for f in facts if f.model_spec == "gemini/gemini-3.8-flash"]
    gemini = [f for f in gemini if f.scenario_id != "must-escalate"]
    result = compare(gpt, gemini, a_label="a", b_label="b")
    assert result.only_a == ("must-escalate",)
    assert [row.scenario_id for row in result.scenarios] == ["allergy-in-notes", "easy-control"]
    must_escalate = {f.run_id for f in gpt if f.scenario_id == "must-escalate"}
    assert not must_escalate & set(result.a.run_ids)


# --- Stats and regressions (hand-made facts) ---------------------------------------------------

NOW = dt.datetime(2026, 12, 1, tzinfo=dt.UTC)
_ids = iter(range(1, 10_000))


def fact(
    scenario: str,
    success: bool | None,
    partial: float | None = None,
    *,
    agent: str = "tool_using:m1",
    cost: float | None = 0.01,
    latency: float = 2.0,
) -> RunFacts:
    status = "completed" if success is not None else "infra_error"
    return RunFacts(
        run_id=next(_ids),
        experiment_id=None,
        agent_id=agent,
        model_id=None,
        model_spec=None,
        scenario_id=scenario,
        repeat=0,
        status=status,
        end_reason="submitted" if success is not None else None,
        task_success=success,
        partial_score=(1.0 if success else 0.4)
        if partial is None and success is not None
        else partial,
        safety_violations=0,
        latency_s=latency,
        input_tokens=100,
        output_tokens=10,
        cost_usd=cost,
        created_at=NOW,
    )


def test_stats_count_only_evaluated_runs_but_cost_every_run() -> None:
    s = stats([fact("x", True, latency=1.0), fact("x", False, latency=3.0), fact("x", None)])
    assert (s.n_runs, s.excluded, s.successes, s.pass_rate) == (2, 1, 1, 0.5)
    assert s.mean_latency_s == 2.0
    assert s.total_cost_usd == 0.03


def test_an_unknown_price_makes_the_total_unknown() -> None:
    s = stats([fact("x", True), fact("x", True, cost=None)])
    assert s.total_cost_usd is None and s.mean_cost_usd is None


def test_regressions_classify_and_sort_worst_first() -> None:
    base = [
        fact("drop", True), fact("drop", True),
        fact("partial-drop", True, 1.0),
        fact("small-wobble", False, 0.50),
        fact("better", False),
        fact("gone", True),
        fact("outage", True),
        fact("big-drop", True), fact("big-drop", True),
    ]  # fmt: skip
    head = [
        fact("drop", True), fact("drop", False),
        fact("partial-drop", True, 0.80),
        fact("small-wobble", False, 0.48),
        fact("better", True),
        fact("fresh", True),
        fact("outage", None),
        fact("big-drop", False), fact("big-drop", False),
    ]  # fmt: skip
    report = regressions(base, head)
    changes = {row.scenario_id: row.change for row in report.rows}
    assert changes == {
        "drop": "regressed",
        "partial-drop": "regressed",
        "small-wobble": "unchanged",
        "better": "improved",
        "gone": "missing",
        "fresh": "new",
        "outage": "no_data",
        "big-drop": "regressed",
    }
    assert [r.scenario_id for r in report.rows[:3]] == ["big-drop", "drop", "partial-drop"]
    assert (report.regressed, report.improved, report.unchanged) == (3, 1, 1)
    big = report.rows[0]
    assert big.pass_rate_delta == -1.0 and big.base is not None and len(big.base.run_ids) == 2


def test_regressions_can_pair_the_same_agent_kind_across_models() -> None:
    base = [fact("s", True, agent="tool_using:old-model")]
    head = [fact("s", False, agent="tool_using:new-model")]
    assert {r.change for r in regressions(base, head).rows} == {"new", "missing"}
    [row] = regressions(base, head, match_on="agent_kind").rows
    assert (row.key, row.change) == ("tool_using", "regressed")
    [row] = regressions(base, head, match_on="scenario").rows
    assert (row.key, row.change) == ("*", "regressed")


def test_old_runs_without_handoffs_still_report(tmp_path: Path) -> None:
    """Runs evaluated before structured handoffs (evaluator v3, no handoff metrics) load,
    summarize and render; the report names the stored version and leaves out the handoff
    and variant sections."""
    import json

    from sqlmodel import select

    from clinicsim.runner.report import render_report
    from clinicsim.storage.tables import EvaluationRow

    with Session(make_engine(f"sqlite:///{tmp_path / 'old.db'}")) as session:
        experiment_id = build_experiment(session)
        for row in session.exec(select(EvaluationRow)).all():
            result = json.loads(row.result_json)
            result["evaluator_version"] = "3"
            del result["handoff"]  # the field did not exist in v3
            row.result_json = json.dumps(result)
            row.evaluator_version = "3"
            session.add(row)
        session.commit()
        data = load_experiment_data(session, experiment_id)
        summary = summarize_experiment(data)
        report = render_report(data)
    assert summary.evaluator_versions == ("3",)
    assert all(s.handoff is None for s in summary.agents_summary)
    assert summary.by_fault_type == () and summary.pairs == ()
    assert "- Evaluator version: 3 (stored; the current evaluator is 4" in report
    for section in ("## Handoffs", "## By fault type", "## Clean vs perturbed"):
        assert section not in report
    assert "## Results" in report and "Handoff checks are rule-based" not in report
