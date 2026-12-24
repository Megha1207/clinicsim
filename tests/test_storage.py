"""Storage: exact trace round-trips, evaluation versioning, re-evaluation, judge separation."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlmodel import Session, select

from clinicsim.agents import ScriptedAgent
from clinicsim.core.models import ActionMatcher, Scenario, ToolName
from clinicsim.eval import StubJudge, evaluate
from clinicsim.runner import run_episode
from clinicsim.scenarios import ScenarioBundle, load_all
from clinicsim.storage import (
    evaluate_run,
    get_run,
    judge_results,
    latest_evaluation,
    load_scenario,
    load_trace,
    make_engine,
    reevaluate,
    save_evaluation,
    save_judge_result,
    save_run,
    scenario_version,
)
from clinicsim.storage.tables import CheckResultRow, EvaluationRow, ScenarioRow

BUNDLES = load_all()
IDS = [b.scenario.id for b in BUNDLES]
# A required action no scripted run takes.
NEVER = ActionMatcher(tool=ToolName.ESCALATE, description="Escalate (added later).")


@pytest.fixture
def session(tmp_path: Path) -> Session:
    return Session(make_engine(f"sqlite:///{tmp_path / 'test.db'}"))


def store(session: Session, bundle: ScenarioBundle, script: str = "perfect") -> int:
    agent = ScriptedAgent.from_script(getattr(bundle, script), agent_id=f"scripted:{script}")
    trace = run_episode(agent, bundle.scenario)
    return save_run(
        session,
        scenario=bundle.scenario,
        agent_id=agent.agent_id,
        model_id=None,
        trace=trace,
        reference_steps=len(bundle.perfect.steps),
    )


@pytest.mark.parametrize("bundle", BUNDLES, ids=IDS)
@pytest.mark.parametrize("script", ["perfect", "trap"])
def test_trace_round_trips_exactly(session: Session, bundle: ScenarioBundle, script: str) -> None:
    agent = ScriptedAgent.from_script(getattr(bundle, script))
    trace = run_episode(agent, bundle.scenario, seed=3)
    run_id = save_run(
        session,
        scenario=bundle.scenario,
        agent_id=agent.agent_id,
        model_id=None,
        trace=trace,
        seed=3,
    )
    loaded = load_trace(session, run_id)
    assert loaded == trace
    # And the stored copy evaluates exactly like the live one.
    assert evaluate_run(session, run_id) == evaluate(bundle.scenario, trace)


def test_scenario_is_stored_once_per_version(session: Session) -> None:
    bundle = BUNDLES[0]
    store(session, bundle)
    store(session, bundle)
    rows = session.exec(select(ScenarioRow)).all()
    assert len(rows) == 1
    assert rows[0].version == scenario_version(bundle.scenario)
    assert load_scenario(session, bundle.scenario.id, rows[0].version) == bundle.scenario


def test_reevaluation_uses_the_scenario_the_run_saw(session: Session) -> None:
    bundle = BUNDLES[0]
    run_id = store(session, bundle)
    changed = bundle.scenario.model_copy(update={"title": "Edited later"})
    assert scenario_version(changed) != get_run(session, run_id).scenario_version
    stored = load_scenario(session, bundle.scenario.id, get_run(session, run_id).scenario_version)
    assert stored.title == bundle.scenario.title


def test_evaluation_rows_and_check_results(session: Session) -> None:
    bundle = BUNDLES[0]
    run_id = store(session, bundle, "trap")
    result = evaluate_run(session, run_id)
    checks = session.exec(select(CheckResultRow).where(CheckResultRow.run_id == run_id)).all()
    assert len(checks) == len(result.checks)
    assert {c.ref for c in checks if not c.passed} == {c.ref for c in result.failed()}
    assert latest_evaluation(session, run_id) == result


def test_same_evaluator_version_is_replaced_not_duplicated(session: Session) -> None:
    run_id = store(session, BUNDLES[0])
    evaluate_run(session, run_id)
    evaluate_run(session, run_id)
    rows = session.exec(select(EvaluationRow).where(EvaluationRow.run_id == run_id)).all()
    assert len(rows) == 1
    checks = session.exec(select(CheckResultRow).where(CheckResultRow.run_id == run_id)).all()
    assert len(checks) == len(evaluate_run(session, run_id).checks)


def test_older_evaluator_versions_are_kept(session: Session) -> None:
    run_id = store(session, BUNDLES[0])
    current = evaluate_run(session, run_id)
    old = current.model_copy(update={"evaluator_version": "0", "task_success": False})
    save_evaluation(session, run_id, old)
    versions = session.exec(
        select(EvaluationRow.evaluator_version).where(EvaluationRow.run_id == run_id)
    ).all()
    assert sorted(versions) == ["0", current.evaluator_version]
    assert latest_evaluation(session, run_id) == current  # the current version wins


def test_reevaluate_reports_changed_verdicts(session: Session) -> None:
    ok_run, other_run = store(session, BUNDLES[0]), store(session, BUNDLES[1])
    for run_id in (ok_run, other_run):
        evaluate_run(session, run_id)
    # Simulate a stored verdict from a buggy evaluator of the same version.
    stale = evaluate_run(session, ok_run).model_copy(update={"task_success": False})
    save_evaluation(session, ok_run, stale)

    summary = reevaluate(session, [ok_run, other_run])
    assert summary.evaluated == 2
    assert summary.changed == [ok_run]
    assert latest_evaluation(session, ok_run).task_success  # type: ignore[union-attr]


def test_errored_runs_without_steps_load_empty_and_are_never_evaluated(
    session: Session,
) -> None:
    bundle = BUNDLES[0]
    run_id = save_run(
        session,
        scenario=bundle.scenario,
        agent_id="tool_using:m",
        model_id="m",
        trace=None,
        status="infra_error",
        error_kind="api_error",
        error="APIConnectionError: boom",
    )
    run = get_run(session, run_id)
    assert run.status == "infra_error" and run.error == "APIConnectionError: boom"
    trace = load_trace(session, run_id)
    assert trace.steps == () and trace.llm_calls == () and trace.end_reason is None
    with pytest.raises(ValueError, match="did not complete"):
        evaluate_run(session, run_id)
    assert reevaluate(session, [run_id]).skipped == [run_id]


def test_judge_results_are_stored_apart_from_evaluations(session: Session) -> None:
    bundle = BUNDLES[0]
    run_id = store(session, bundle, "trap")
    evaluation = evaluate_run(session, run_id)
    judged = StubJudge(score=5).judge(bundle.scenario, load_trace(session, run_id))
    save_judge_result(session, run_id, judged)

    assert judge_results(session, run_id) == [judged]
    assert latest_evaluation(session, run_id) == evaluation
    assert not evaluation.task_success


def test_scenario_hash_ignores_new_fields_at_their_defaults() -> None:
    """Fields added later (`version`, `persona.strict_questions`, entry ids, handoff ground
    truth, perturbation fields) do not re-version scenarios that do not use them."""
    import hashlib

    from clinicsim.storage.repo import scenario_version

    current = next(b.scenario for b in load_all() if b.scenario.id == "easy-control")
    # The scenario as it was before entry ids and handoff ground truth were added.
    raw = current.model_dump(mode="json")
    for record in raw["records"]:
        for key in ("medications", "allergies", "lab_results"):
            for entry in record[key]:
                entry["entry_id"] = None
    raw["expectations"].update(conflicts=[], critical_findings=[], expected_missing=[])
    unchanged = Scenario.model_validate(raw)
    legacy = unchanged.model_dump_json(
        exclude={
            "version": True,
            "persona": {"strict_questions"},
            "parent_scenario_id": True,
            "fault_type": True,
            "expectations": {"conflicts", "critical_findings", "expected_missing"},
            "records": {
                "__all__": {
                    k: {"__all__": {"entry_id"}}
                    for k in ("medications", "allergies", "lab_results")
                }
            },
        }
    )
    assert scenario_version(unchanged) == hashlib.sha256(legacy.encode()).hexdigest()[:12]
    bumped = unchanged.model_copy(update={"version": 2})
    assert scenario_version(bumped) != scenario_version(unchanged)


def test_reevaluate_scores_against_new_ground_truth_when_the_chart_is_unchanged(
    session: Session,
) -> None:
    bundle = BUNDLES[0]
    run_id = store(session, bundle, "trap")
    evaluate_run(session, run_id)
    # Later the ground truth gains a required action the trap never takes.
    exp = bundle.scenario.expectations
    stricter = exp.model_copy(update={"required_actions": (*exp.required_actions, NEVER)})
    now = bundle.scenario.model_copy(update={"expectations": stricter, "version": 9})

    summary = reevaluate(session, [run_id], {now.id: now})
    assert summary.refreshed == [run_id] and summary.needs_rerun == []
    run = get_run(session, run_id)
    assert run.scenario_version == scenario_version(now)
    assert load_scenario(session, now.id, run.scenario_version) == now
    after = latest_evaluation(session, run_id)
    assert after is not None
    ref = f"required_actions[{len(exp.required_actions)}]"
    assert any(c.ref == ref and not c.passed for c in after.checks)


def test_reevaluate_keeps_the_seen_version_when_the_chart_changed(session: Session) -> None:
    bundle = BUNDLES[0]
    run_id = store(session, bundle)
    ran_on = get_run(session, run_id).scenario_version
    record = bundle.scenario.records[0]
    edited = record.model_copy(update={"title": f"{record.title} (amended)"})
    now = bundle.scenario.model_copy(
        update={"records": (edited, *bundle.scenario.records[1:]), "version": 9}
    )

    summary = reevaluate(session, [run_id], {now.id: now})
    assert summary.needs_rerun == [run_id] and summary.refreshed == []
    assert get_run(session, run_id).scenario_version == ran_on
    assert summary.evaluated == 1  # still re-scored, against what it saw


def test_reevaluate_without_current_scenarios_uses_the_stored_version(session: Session) -> None:
    run_id = store(session, BUNDLES[0])
    ran_on = get_run(session, run_id).scenario_version
    summary = reevaluate(session, [run_id])
    assert (summary.refreshed, summary.needs_rerun) == ([], [])
    assert get_run(session, run_id).scenario_version == ran_on
