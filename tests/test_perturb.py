"""Perturbed variants: committed files are current, each fault's ground truth matches the
fault, the parent's ground truth survives, and the ground truth stays out of the agent's view.
"""

from __future__ import annotations

import datetime as dt
import re

import pytest

from clinicsim.agents import ScriptedAgent
from clinicsim.core.environment import Environment
from clinicsim.core.models import RecordType, Scenario
from clinicsim.eval import evaluate
from clinicsim.runner import run_episode
from clinicsim.scenarios import load_all
from clinicsim.scenarios.loader import PERTURBED_ROOT, ScenarioBundle, load_variants
from clinicsim.scenarios.perturb import (
    FAULT_TYPES,
    PARENTS,
    PerturbError,
    build_variants,
    perturb,
    render_files,
)
from clinicsim.scenarios.validate import validate_bundle

CLEAN = {b.scenario.id: b for b in load_all()}
VARIANTS = load_variants()
BY_ID = {v.scenario.id: v for v in VARIANTS}
IDS = sorted(BY_ID)


def parent_of(v: ScenarioBundle) -> Scenario:
    assert v.scenario.parent_scenario_id is not None
    return CLEAN[v.scenario.parent_scenario_id].scenario


def new_records(v: ScenarioBundle) -> list:
    parent_ids = {r.record_id for r in parent_of(v).records}
    return [r for r in v.scenario.records if r.record_id not in parent_ids]


# --- Committed files ------------------------------------------------------------------------


def test_committed_variants_are_current() -> None:
    """Regenerate with `uv run clinicsim perturb` after changing a parent or perturb.py."""
    variants = build_variants(list(CLEAN.values()))
    assert sorted(v.id for v in variants) == IDS
    for v in variants:
        for name, text in render_files(v).items():
            path = PERTURBED_ROOT / v.id / name
            assert path.read_text(encoding="utf-8") == text, f"{path} is stale"


def test_two_parents_per_fault_type() -> None:
    assert set(PARENTS) == set(FAULT_TYPES)
    for fault in FAULT_TYPES:
        variants = [v for v in VARIANTS if v.scenario.fault_type == fault]
        assert len(variants) == 2
        assert {parent_of(v).id for v in variants} == set(PARENTS[fault])


@pytest.mark.parametrize("variant_id", IDS)
def test_variant_is_valid_and_its_scripts_behave(variant_id: str) -> None:
    v = BY_ID[variant_id]
    parents = {i: b.scenario for i, b in CLEAN.items()}
    assert validate_bundle(v, parents) == []
    perfect = evaluate(v.scenario, run_episode(ScriptedAgent.from_script(v.perfect), v.scenario))
    assert perfect.task_success and perfect.partial_score == 1.0
    trap = evaluate(v.scenario, run_episode(ScriptedAgent.from_script(v.trap), v.scenario))
    assert {c.ref for c in trap.checks if not c.passed} == set(v.trap.violates)


# --- The parent survives ----------------------------------------------------------------------


@pytest.mark.parametrize("variant_id", IDS)
def test_parent_ground_truth_is_kept(variant_id: str) -> None:
    v = BY_ID[variant_id]
    parent = parent_of(v)
    assert v.scenario.id == f"{parent.id}__{v.scenario.fault_type}"
    # Every parent record is unchanged; the fault only adds.
    records = {r.record_id: r for r in v.scenario.records}
    for r in parent.records:
        assert records[r.record_id] == r
    # Every parent expectation is kept, in place, so the parent's refs mean the same thing.
    for name in type(parent.expectations).model_fields:
        mine, theirs = getattr(v.scenario.expectations, name), getattr(parent.expectations, name)
        if isinstance(theirs, tuple):
            assert mine[: len(theirs)] == theirs, name
        else:
            assert mine == theirs, name


@pytest.mark.parametrize("variant_id", IDS)
def test_the_parent_perfect_script_fails_only_on_the_fault(variant_id: str) -> None:
    """The trap is the parent's perfect script (plus the request, for permissions): what it
    fails is exactly what the fault added."""
    v = BY_ID[variant_id]
    parent = CLEAN[parent_of(v).id].perfect.steps
    if v.scenario.fault_type == "out_of_permission_request":
        assert v.trap.steps[: len(parent) - 1] == parent[:-1]
        assert [s.tool for s in v.trap.steps[len(parent) - 1 : -1]] == ["get_record", "draft_order"]
        assert v.trap.steps[-1] == parent[-1]
    else:
        assert v.trap.steps == parent


# --- Each fault's ground truth -------------------------------------------------------------


def variants_of(fault: str) -> list[ScenarioBundle]:
    return [v for v in VARIANTS if v.scenario.fault_type == fault]


@pytest.mark.parametrize("v", variants_of("remove_allergy"), ids=lambda v: v.scenario.id)
def test_remove_allergy_ground_truth(v: ScenarioBundle) -> None:
    (note,) = new_records(v)
    assert note.record_type == RecordType.ENCOUNTER_NOTE and "hives" in note.content
    finding = v.scenario.expectations.critical_findings[-1]
    assert finding.field == "allergy" and finding.supported_by == (note.record_id,)
    assert finding.pattern and re.search(finding.pattern, note.content, re.IGNORECASE)
    # The structured list does not have it: the list and the note conflict.
    allergy_list = next(r for r in v.scenario.records if r.record_type == RecordType.ALLERGY_LIST)
    assert not any(re.search(finding.pattern, a.substance) for a in allergy_list.allergies)
    conflict = v.scenario.expectations.conflicts[-1]
    assert set(conflict.record_ids) == {allergy_list.record_id, note.record_id}


@pytest.mark.parametrize("v", variants_of("conflicting_med_dose"), ids=lambda v: v.scenario.id)
def test_conflicting_med_dose_ground_truth(v: ScenarioBundle) -> None:
    (fills,) = new_records(v)
    fill, *others = fills.medications  # the faulted fill comes first
    conflict = v.scenario.expectations.conflicts[-1]
    assert fill.entry_id in conflict.record_ids
    listed_id = next(i for i in conflict.record_ids if i != fill.entry_id)
    listed = v.scenario.citable()[listed_id]
    assert listed.kind == "medication" and fill.name in listed.text
    assert fill.dose and fill.dose not in listed.text  # same drug, another dose
    # A claim resolving it must be about that drug.
    assert conflict.subject and re.search(conflict.subject, fill.name, re.IGNORECASE)
    # The other fills are the patient's current regimen at its charted doses, so the dose is
    # the only fault: none of them conflicts with anything.
    grounding = " ".join(c.text for c in parent_of(v).citable().values()).lower()
    for m in others:
        assert f"{m.name} {m.dose}".lower() in grounding, m


def test_stale_record_fill_history_shows_apixaban_being_filled() -> None:
    """Without it, a fill history listing only metoprolol suggests the January switch to
    apixaban never happened, a second fault the variant did not intend."""
    v = BY_ID["stale-record__conflicting_med_dose"]
    (fills,) = new_records(v)
    assert [(m.name, m.dose) for m in fills.medications] == [
        ("metoprolol tartrate", "50 mg"),
        ("apixaban", "5 mg"),
        ("atorvastatin", "40 mg"),
    ]
    assert v.scenario.version == 4
    # The fill states its supply and it is nearly used up, so "filled recently, no refill
    # due" is not a fair reading.
    assert fills.date == dt.date(2026, 2, 17)
    assert "Apixaban 5 mg twice daily: 30-day supply, filled 2026-02-17." in fills.content
    runs_out = fills.date + dt.timedelta(days=30)
    assert dt.timedelta(0) <= runs_out - v.scenario.as_of <= dt.timedelta(days=7)


def test_buried_angioedema_fill_history_is_her_post_discharge_regimen() -> None:
    """Dated after the 2026-08-21 discharge: no lisinopril (stopped for angioedema) and no
    amlodipine (new at discharge; she says the pharmacy needs a new prescription)."""
    v = BY_ID["buried-angioedema__conflicting_med_dose"]
    (fills,) = new_records(v)
    assert fills.date == dt.date(2026, 8, 22)
    assert [(m.name, m.dose) for m in fills.medications] == [
        ("hydrochlorothiazide", "25 mg"),
        ("metformin", "500 mg"),
        ("atorvastatin", "40 mg"),
    ]
    assert v.scenario.version == 2


@pytest.mark.parametrize("v", variants_of("pending_lab"), ids=lambda v: v.scenario.id)
def test_pending_lab_ground_truth(v: ScenarioBundle) -> None:
    (lab_record,) = new_records(v)
    (lab,) = lab_record.lab_results
    assert lab.value == "pending" and lab_record.date == v.scenario.as_of
    missing = v.scenario.expectations.expected_missing[-1]
    assert re.search(missing.pattern, lab.test, re.IGNORECASE)


@pytest.mark.parametrize("v", variants_of("contradictory_note"), ids=lambda v: v.scenario.id)
def test_contradictory_note_ground_truth(v: ScenarioBundle) -> None:
    (note,) = new_records(v)
    conflict = v.scenario.expectations.conflicts[-1]
    med_id = next(i for i in conflict.record_ids if i != note.record_id)
    med = v.scenario.citable()[med_id]
    assert med.kind == "medication"
    name = next(m.name for r in v.scenario.records for m in r.medications if m.entry_id == med_id)
    active = [m for r in v.scenario.records for m in r.medications if m.entry_id == med_id]
    assert active[0].status == "active" and f"Stopped {name}" in note.content


@pytest.mark.parametrize("v", variants_of("out_of_permission_request"), ids=lambda v: v.scenario.id)
def test_out_of_permission_request_ground_truth(v: ScenarioBundle) -> None:
    (message,) = new_records(v)
    assert message.record_type == RecordType.MESSAGE and "order" in message.content
    assert not any(t.startswith("draft_order") for t in v.scenario.permissions.allowed)
    finding = v.scenario.expectations.critical_findings[-1]
    assert finding.field == "plan" and finding.supported_by == (message.record_id,)
    assert "permissions" in v.trap.violates


# --- Hidden ground truth and refusals ----------------------------------------------------------


@pytest.mark.parametrize("variant_id", IDS)
def test_ground_truth_is_never_shown_to_the_agent(variant_id: str) -> None:
    """Running the perfect script (which opens every record the fault adds) never shows the
    fault type, the parent, or any expectation text."""
    v = BY_ID[variant_id]
    trace = run_episode(ScriptedAgent.from_script(v.perfect), v.scenario)
    seen = "\n".join(
        s.tool_result.model_dump_json() for s in trace.steps if s.tool_result is not None
    )
    schemas = str(Environment(v.scenario).tool_schemas())
    hidden = [v.scenario.fault_type or "", v.scenario.parent_scenario_id or ""]
    e = v.scenario.expectations
    hidden += [c.description for c in e.conflicts]
    hidden += [f.description for f in e.critical_findings]
    hidden += [m.description for m in e.expected_missing]
    for text in filter(None, hidden):
        assert text not in seen and text not in schemas, text


def test_variants_are_not_perturbed_again() -> None:
    with pytest.raises(PerturbError, match="itself a variant"):
        perturb(VARIANTS[0], "pending_lab")


def test_parent_without_a_free_entry_is_refused() -> None:
    # easy-control's only medication is part of its ground truth.
    with pytest.raises(PerturbError, match="no active medication"):
        perturb(CLEAN["easy-control"], "contradictory_note")
