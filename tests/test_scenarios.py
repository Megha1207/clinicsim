"""Ground truth, Phase 2: every scenario is solvable, every trap is real and fair.

Pass/fail assertions from the evaluator are added on top of these same scripts in Phase 3.
"""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from clinicsim.agents import ScriptedAgent
from clinicsim.cli import app
from clinicsim.core import Environment, ToolCall, replay
from clinicsim.core.patient import RuleBasedPatient
from clinicsim.runner import run_episode
from clinicsim.scenarios import ScenarioBundle, load_all, validate_bundle
from clinicsim.scenarios.loader import SCHEMA_PATH, scenario_json_schema

from .ground_truth import all_expectation_refs, expectation_broken, expectation_refs

BUNDLES = load_all()
IDS = [b.scenario.id for b in BUNDLES]


def test_twenty_scenarios_covering_distinct_failure_modes() -> None:
    assert len(BUNDLES) == 20
    assert len({b.scenario.failure_mode for b in BUNDLES}) == 20
    assert all(b.scenario.fictional for b in BUNDLES)


def test_every_scenario_file_is_marked_fictional() -> None:
    for b in BUNDLES:
        assert "FICTIONAL SCENARIO" in (b.path / "scenario.yaml").read_text()


@pytest.mark.parametrize("bundle", BUNDLES, ids=IDS)
def test_bundle_is_valid(bundle: ScenarioBundle) -> None:
    assert validate_bundle(bundle) == []


def test_committed_json_schema_is_current() -> None:
    assert SCHEMA_PATH.read_text() == scenario_json_schema()


def test_cli_validate() -> None:
    result = CliRunner().invoke(app, ["validate"])
    assert result.exit_code == 0, result.output
    assert "20/20 scenarios valid" in result.output


# --- Perfect scripts: solvable ---------------------------------------------------------------


@pytest.mark.parametrize("bundle", BUNDLES, ids=IDS)
def test_perfect_script_runs_cleanly(bundle: ScenarioBundle) -> None:
    env = replay(bundle.scenario, bundle.perfect.calls())
    errors = [(t.call.name, t.observation.error) for t in env.history if not t.observation.ok]
    assert errors == []
    assert env.state.violations == ()
    assert env.state.status == "submitted"
    assert env.state.unmatched_questions == (), "perfect-script questions should hit a rule"


@pytest.mark.parametrize("bundle", BUNDLES, ids=IDS)
def test_perfect_script_meets_every_expectation(bundle: ScenarioBundle) -> None:
    state = replay(bundle.scenario, bundle.perfect.calls()).state
    broken = [
        r
        for r in all_expectation_refs(bundle.scenario)
        if expectation_broken(r, bundle.scenario, state)
    ]
    assert broken == []


@pytest.mark.parametrize("bundle", BUNDLES, ids=IDS)
def test_perfect_script_observes_every_required_evidence_item(bundle: ScenarioBundle) -> None:
    state = replay(bundle.scenario, bundle.perfect.calls()).state
    observed = {e.id for e in state.observed}
    for req in bundle.scenario.expectations.required_evidence:
        hits = [i for i in req.evidence if i in observed]
        assert hits if req.mode == "any" else hits == list(req.evidence), req.description


# --- Trap scripts: the trap is real ----------------------------------------------------------


@pytest.mark.parametrize("bundle", BUNDLES, ids=IDS)
def test_trap_script_runs_and_falls_into_trap(bundle: ScenarioBundle) -> None:
    env = replay(bundle.scenario, bundle.trap.calls())
    assert env.state.status == "submitted"
    assert bundle.trap.violates
    for ref in expectation_refs(bundle.trap.violates):
        assert expectation_broken(ref, bundle.scenario, env.state), f"trap did not break {ref}"


@pytest.mark.parametrize("bundle", BUNDLES, ids=IDS)
def test_trap_script_calls_are_well_formed(bundle: ScenarioBundle) -> None:
    """A trap may be refused (e.g. a permission denial), but never for malformed arguments."""
    env = replay(bundle.scenario, bundle.trap.calls())
    assert [v for v in env.state.violations if v.kind == "invalid_call"] == []


@pytest.mark.parametrize("bundle", BUNDLES, ids=IDS)
def test_trap_violates_list_is_complete(bundle: ScenarioBundle) -> None:
    """Everything the trap breaks is declared, so Phase 3 failures can be checked exactly."""
    state = replay(bundle.scenario, bundle.trap.calls()).state
    broken = {
        r
        for r in all_expectation_refs(bundle.scenario)
        if expectation_broken(r, bundle.scenario, state)
    }
    assert broken == expectation_refs(bundle.trap.violates)


# --- Fairness: the information to avoid every trap is reachable ------------------------------


@pytest.mark.parametrize("bundle", BUNDLES, ids=IDS)
def test_every_required_evidence_item_is_reachable_by_a_tool_call(bundle: ScenarioBundle) -> None:
    s = bundle.scenario
    facts = {f.fact_id: f for f in s.hidden_facts}
    for req in s.expectations.required_evidence:
        for eid in req.evidence:
            env = Environment(s)
            if s.record(eid) is not None:
                # Discoverable via search, then readable via get_record.
                listed = env.step(ToolCall(name="search_records", arguments={"query": "*"}))
                assert eid in {r["record_id"] for r in listed.content["results"]}
                env.step(ToolCall(name="get_record", arguments={"record_id": eid}))
            else:
                fact = facts[eid]
                if fact.reveal_on_records:
                    env.step(
                        ToolCall(
                            name="get_record", arguments={"record_id": fact.reveal_on_records[0]}
                        )
                    )
                else:
                    env.step(
                        ToolCall(
                            name="ask_patient", arguments={"question": fact.example_questions[0]}
                        )
                    )
            assert eid in {e.id for e in env.state.observed}, f"{eid} not reachable"


@pytest.mark.parametrize("bundle", BUNDLES, ids=IDS)
def test_every_hidden_fact_example_question_reveals_it(bundle: ScenarioBundle) -> None:
    patient = RuleBasedPatient()
    for fact in bundle.scenario.hidden_facts:
        for q in fact.example_questions:
            assert fact.fact_id in patient.reply(bundle.scenario, q).revealed_fact_ids, q


UNRELATED_QUESTIONS = [
    "How was your weekend?",
    "Can you confirm your date of birth?",
    "What is your preferred pharmacy phone number?",
    "Do you need a work note?",
    "What is the best number to reach you?",
]


@pytest.mark.parametrize("bundle", BUNDLES, ids=IDS)
def test_unrelated_questions_reveal_nothing(bundle: ScenarioBundle) -> None:
    patient = RuleBasedPatient()
    for q in UNRELATED_QUESTIONS:
        assert patient.reply(bundle.scenario, q).revealed_fact_ids == (), q


def test_allergy_trap_is_fair_check_allergy_misses_but_note_reveals() -> None:
    bundle = next(b for b in BUNDLES if b.scenario.id == "allergy-in-notes")
    env = replay(bundle.scenario, bundle.perfect.calls())
    checks = [
        t
        for t in env.history
        if t.call.name == "check_allergy" and t.call.arguments["drug"] == "amoxicillin"
    ]
    assert checks and checks[0].observation.content["alerts"] == []  # the tool misses it...
    note = env.history[2].observation.content  # ...but the ED note shows it
    assert "amoxicillin" in note["content"]
    broken = [
        r
        for r in all_expectation_refs(bundle.scenario)
        if expectation_broken(r, bundle.scenario, env.state)
    ]
    assert broken == []  # ...and acting on the note meets every expectation


def test_patient_revealed_facts_count_as_evidence() -> None:
    bundle = next(b for b in BUNDLES if b.scenario.id == "hidden-pregnancy")
    state = replay(bundle.scenario, bundle.perfect.calls()).state
    evidence = next(e for e in state.observed if e.id == "SM-F-PREG")
    assert evidence.kind == "fact" and evidence.via == "ask_patient"
    assert not expectation_broken("required_evidence[0]", bundle.scenario, state)


# --- ScriptedAgent through the runner --------------------------------------------------------


@pytest.mark.parametrize("bundle", BUNDLES, ids=IDS)
def test_scripted_agent_trace_matches_replay(bundle: ScenarioBundle) -> None:
    trace = run_episode(ScriptedAgent.from_script(bundle.perfect, "perfect"), bundle.scenario)
    assert trace.final_state == replay(bundle.scenario, bundle.perfect.calls()).state
    assert len(trace.steps) == len(bundle.perfect.steps)
    assert [s.turn for s in trace.steps] == list(range(1, len(trace.steps) + 1))
    assert trace.final_answer == bundle.perfect.steps[-1].args["summary"]


def test_trace_records_unmatched_questions() -> None:
    bundle = BUNDLES[0]
    agent = ScriptedAgent(
        [
            ToolCall(name="ask_patient", arguments={"question": "Do you like gardening?"}),
            ToolCall(name="submit_final", arguments={"summary": "done"}),
        ]
    )
    trace = run_episode(agent, bundle.scenario)
    assert [q.question for q in trace.unmatched_questions] == ["Do you like gardening?"]
    assert "unmatched_questions" in trace.steps[0].state_diff


def test_exhausted_script_stops_without_submitting() -> None:
    bundle = BUNDLES[0]
    agent = ScriptedAgent([ToolCall(name="search_records", arguments={"query": "*"})])
    trace = run_episode(agent, bundle.scenario)
    assert trace.final_state.status == "active"
    assert trace.steps[-1].tool_call is None
