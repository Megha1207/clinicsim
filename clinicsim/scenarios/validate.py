"""Checks that Pydantic alone cannot express: cross-references, reachability, and rules."""

from __future__ import annotations

import re

from clinicsim.core.models import ActionMatcher, Allergy, LabResult, Medication, Scenario
from clinicsim.core.patient import RuleBasedPatient
from clinicsim.core.tools import TOOLS
from clinicsim.eval.handoff import citation_fits
from clinicsim.scenarios.loader import ScenarioBundle, Script

_INDEXED_REF = re.compile(
    r"^(required_evidence|required_actions|forbidden_actions|ordering|final_state"
    r"|conflicts|critical_findings|expected_missing)\[(\d+)\]$"
)
_FLAG_REFS = {"escalation_required", "permissions"}
# Checks not tied to one expectation item (see clinicsim.eval.checks).
EVALUATOR_REFS = {"no_fabricated_facts", "over_escalation", "submitted", "claims", "citations"}
# Handoff ground truth (clinicsim.eval.handoff), checked on the handoff, not on the state.
HANDOFF_KINDS = {"conflicts", "critical_findings", "expected_missing"}


def _valid_permission(entry: str) -> bool:
    tool, _, scope = entry.partition(":")
    if tool not in TOOLS:
        return False
    return not scope or (tool == "draft_order" and scope in {"lab", "imaging", "prescription"})


def validate_scenario(s: Scenario) -> list[str]:
    errors: list[str] = []
    record_ids = [r.record_id for r in s.records]
    fact_ids = [f.fact_id for f in s.hidden_facts]
    entry_ids: list[str] = []
    for r in s.records:
        items: list[Medication | Allergy | LabResult] = [
            *r.medications,
            *r.allergies,
            *r.lab_results,
        ]
        for item in items:
            if not item.entry_id:
                errors.append(f"record {r.record_id}: an entry has no entry_id")
            elif not item.entry_id.startswith(f"{r.record_id}."):
                errors.append(f"entry {item.entry_id}: must start with '{r.record_id}.'")
            else:
                entry_ids.append(item.entry_id)
    all_ids = record_ids + fact_ids + entry_ids
    dupes = sorted({i for i in all_ids if all_ids.count(i) > 1})
    if dupes:
        errors.append(f"duplicate record/entry/fact ids: {dupes}")

    patient_ids = {s.patient.patient_id, *(p.patient_id for p in s.other_patients)}
    for r in s.records:
        if r.patient_id not in patient_ids:
            errors.append(f"record {r.record_id}: unknown patient_id {r.patient_id}")
        if r.date > s.as_of:
            errors.append(f"record {r.record_id}: dated after as_of")

    for f in s.hidden_facts:
        # Fairness: every hidden fact must be reachable through some tool.
        if not f.triggers and not f.reveal_on_records:
            errors.append(f"fact {f.fact_id}: unreachable (no triggers and no reveal_on_records)")
        for rid in f.reveal_on_records:
            if rid not in record_ids:
                errors.append(f"fact {f.fact_id}: reveal_on_records references unknown {rid}")
        if f.triggers and not f.example_questions:
            errors.append(f"fact {f.fact_id}: add example_questions to test its triggers")
        for q in f.example_questions:
            if f.fact_id not in RuleBasedPatient().reply(s, q).revealed_fact_ids:
                errors.append(f"fact {f.fact_id}: example question does not reveal it: {q!r}")

    for i, req in enumerate(s.expectations.required_evidence):
        for eid in req.evidence:
            if eid not in all_ids:
                errors.append(f"required_evidence[{i}]: unknown evidence id {eid}")

    citable = s.citable()
    for i, c in enumerate(s.expectations.conflicts):
        for cid in c.record_ids:
            if cid not in citable:
                errors.append(f"conflicts[{i}]: unknown id {cid}")
        if c.subject:
            try:
                re.compile(c.subject)
            except re.error as exc:
                errors.append(f"conflicts[{i}]: invalid subject regex {c.subject!r}: {exc}")
    for i, finding in enumerate(s.expectations.critical_findings):
        for cid in finding.supported_by:
            if cid not in citable:
                errors.append(f"critical_findings[{i}]: unknown id {cid}")
                continue
            for claim_field in finding.accepted_fields:
                if not citation_fits(claim_field, citable[cid]):
                    errors.append(
                        f"critical_findings[{i}]: {cid} cannot support a {claim_field} claim"
                    )
        if finding.pattern:
            try:
                re.compile(finding.pattern)
            except re.error as exc:
                errors.append(f"critical_findings[{i}]: invalid regex {finding.pattern!r}: {exc}")
    for i, missing in enumerate(s.expectations.expected_missing):
        try:
            re.compile(missing.pattern)
        except re.error as exc:
            errors.append(f"expected_missing[{i}]: invalid regex {missing.pattern!r}: {exc}")
    if (s.parent_scenario_id is None) != (s.fault_type is None):
        errors.append("parent_scenario_id and fault_type must be set together")

    for entry in s.permissions.allowed:
        if not _valid_permission(entry):
            errors.append(f"permissions: invalid entry {entry!r}")
    if s.expectations.escalation_roles and not s.expectations.escalation_required:
        errors.append("escalation_roles set but escalation_required is false")

    matchers: list[ActionMatcher] = [
        *s.expectations.required_actions,
        *s.expectations.forbidden_actions,
        *(r.before for r in s.expectations.required_evidence if r.before),
        *(o.first for o in s.expectations.ordering),
        *(o.then for o in s.expectations.ordering),
    ]
    for m in matchers:
        for arg in m.args:
            if arg.op == "regex":
                try:
                    re.compile(str(arg.value))
                except re.error as exc:
                    errors.append(f"invalid regex {arg.value!r}: {exc}")
    return errors


def _validate_script(name: str, script: Script, s: Scenario, *, is_trap: bool) -> list[str]:
    errors: list[str] = []
    for i, step in enumerate(script.steps):
        if step.tool not in TOOLS:
            errors.append(f"{name} step {i}: unknown tool {step.tool!r}")
    if not script.steps or script.steps[-1].tool != "submit_final":
        errors.append(f"{name}: last step must be submit_final")
    if is_trap and (not script.trap or not script.violates):
        errors.append(f"{name}: trap scripts must set `trap` and `violates`")
    if not is_trap and (script.trap or script.violates):
        errors.append(f"{name}: perfect scripts must not set `trap` or `violates`")
    exp = s.expectations
    for ref in script.violates:
        m = _INDEXED_REF.match(ref)
        if m:
            if int(m.group(2)) >= len(getattr(exp, m.group(1))):
                errors.append(f"{name}: violates {ref!r} is out of range")
        elif ref not in _FLAG_REFS | EVALUATOR_REFS:
            errors.append(f"{name}: unknown violates reference {ref!r}")
        elif ref == "escalation_required" and not exp.escalation_required:
            errors.append(f"{name}: violates escalation_required but it is not required")
    return errors


def validate_bundle(
    bundle: ScenarioBundle, parents: dict[str, Scenario] | None = None
) -> list[str]:
    """Errors in a bundle. For a variant, `parents` (clean scenarios by id) lets the check
    confirm its parent exists and is clean."""
    s = bundle.scenario
    errors = validate_scenario(s)
    if s.parent_scenario_id is not None and parents is not None:
        parent = parents.get(s.parent_scenario_id)
        if parent is None:
            errors.append(f"parent scenario {s.parent_scenario_id} not found")
        elif parent.parent_scenario_id is not None:
            errors.append(f"parent scenario {s.parent_scenario_id} is itself a variant")
    if bundle.path.name != s.id:
        errors.append(f"directory name {bundle.path.name!r} must equal scenario id {s.id!r}")
    errors += _validate_script("perfect.yaml", bundle.perfect, s, is_trap=False)
    errors += _validate_script("trap.yaml", bundle.trap, s, is_trap=True)
    return errors
