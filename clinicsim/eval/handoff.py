"""Deterministic checks of the structured handoff (no LLM judge).

A claim is checked against what it cites:

- Failing the task (critical): a cited id that does not exist, a cited id the agent never
  observed, or a dose or lab value the agent never observed anywhere (invented).
- Reported only (minor): a claim citing nothing, a citation of something the agent made itself
  (its own note, e.g. NOTE-001, or order, e.g. ORD-001: it exists, but it is not evidence of
  what the chart says), a citation whose
  kind cannot support the claim's field (a lab value citing a medication list), or a value
  that was observed but is not in the cited sources.

Ground truth in `expectations` adds two more critical checks: every expected conflict is
flagged (listed as unresolved, or both sides cited across the claims that mention its
subject), and every critical finding (and expected missing item) is reported under one of
its accepted fields.

Runs from before structured handoffs (no `final_state.handoff`) get none of these checks,
so re-evaluating them gives the same result as before.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal

from clinicsim.core.handoff import Handoff, HandoffClaim
from clinicsim.core.knowledge import normalize_drug
from clinicsim.core.models import (
    Citable,
    ClaimField,
    ExpectedConflict,
    Frozen,
    RecordType,
    Scenario,
)
from clinicsim.core.trace import Trace
from clinicsim.eval.fabrication import (
    build_grounding,
    extract_claims,
    fabrication_reason,
    grounding_from_text,
)
from clinicsim.eval.models import CheckResult, HandoffMetrics
from clinicsim.eval.trace_view import step_refs

_NOTES = {RecordType.ENCOUNTER_NOTE, RecordType.MESSAGE}
# What each claim field may cite. History and plan claims may cite anything.
_RECORD_TYPES: dict[ClaimField, set[RecordType]] = {
    "lab": {RecordType.LAB},
    "medication": {RecordType.MED_LIST, *_NOTES},
    "allergy": {RecordType.ALLERGY_LIST, *_NOTES},
}
_ENTRY_KINDS: dict[ClaimField, set[str]] = {
    "lab": {"lab"},
    "medication": {"medication"},
    "allergy": {"allergy"},
}
_FACTS_ALLOWED: set[ClaimField] = {"medication", "allergy", "history", "plan"}


def citation_fits(claim_field: ClaimField, cited: Citable) -> bool:
    """Whether a source of this kind can support a claim about `claim_field`."""
    if claim_field in ("history", "plan"):
        return True
    if cited.kind == "fact":
        return claim_field in _FACTS_ALLOWED
    if cited.kind == "record":
        return cited.record_type in _RECORD_TYPES[claim_field]
    return cited.kind in _ENTRY_KINDS[claim_field]


@dataclass
class ClaimAssessment:
    claim: HandoffClaim
    critical: list[str] = field(default_factory=list)  # fail the task
    minor: list[str] = field(default_factory=list)  # reported only
    unknown: int = 0
    own_notes: int = 0
    own_orders: int = 0
    unobserved: int = 0
    uncited: bool = False
    wrong_type: int = 0
    other_patient: int = 0
    invented: int = 0
    not_in_citation: int = 0
    values: int = 0  # doses and lab values stated

    @property
    def supported(self) -> bool:
        return not self.critical and not self.minor


def _observed_ids(scenario: Scenario, trace: Trace, citable: dict[str, Citable]) -> set[str]:
    """Records the agent opened (and every entry in them), and facts it learned."""
    state = trace.final_state
    seen = set(state.retrieved_records) | set(state.revealed_facts)
    return seen | {i for i, c in citable.items() if c.record_id in seen}


def assess_claims(scenario: Scenario, trace: Trace, handoff: Handoff) -> list[ClaimAssessment]:
    citable = scenario.citable()
    observed = _observed_ids(scenario, trace, citable)
    everything = build_grounding(scenario, trace)
    # What the agent drafted: a plan claim may state its own order's dose (a reduced dose,
    # say), which the chart does not document. Matched exactly too.
    drafted = grounding_from_text(
        "\n".join(
            f"{o.details.get('name', '')} {o.details.get('dose', '')}"
            for o in trace.final_state.pending_orders
        )
    )
    own_notes = {n.note_id for n in trace.final_state.notes}
    own_orders = {o.order_id for o in trace.final_state.pending_orders}
    out = []
    for claim in handoff.claims:
        a = ClaimAssessment(claim)
        if not claim.cited_record_ids:
            a.uncited = True
            a.minor.append("cites nothing")
        known: list[Citable] = []
        for cid in claim.cited_record_ids:
            cited = citable.get(cid)
            if cited is None and cid in own_notes:
                a.own_notes += 1
                a.minor.append(f"cites agent-written note {cid}")
            elif cited is None and cid in own_orders:
                a.own_orders += 1
                a.minor.append(f"cites agent-drafted order {cid}")
            elif cited is None:
                a.unknown += 1
                a.critical.append(f"cites {cid}, which does not exist")
            elif cid not in observed:
                a.unobserved += 1
                a.critical.append(f"cites {cid}, which the agent never opened or learned")
            else:
                known.append(cited)
                if cited.patient_id not in (None, scenario.patient.patient_id):
                    a.other_patient += 1
                    a.critical.append(f"cites {cid}, another patient's record")
                elif not citation_fits(claim.field, cited):
                    a.wrong_type += 1
                    a.minor.append(f"a {claim.field} claim cannot rest on {cid} ({_kind(cited)})")
        cited_grounding = grounding_from_text("\n".join(c.text for c in known))
        for value in extract_claims(claim.text, "claim"):
            a.values += 1
            # A handoff states the chart's values, so doses must match exactly: a multiple of
            # a documented dose (80 mg for a charted 40 mg) counts as invented.
            reason = fabrication_reason(value, everything, exact=True)
            own_order = claim.field == "plan" and not fabrication_reason(value, drafted, exact=True)
            if own_order:
                reason = None
            if reason is not None:
                a.invented += 1
                a.critical.append(f"'{value.text.strip()}': {reason}")
                continue
            # Observed somewhere: is it in what the claim cites? Doses of drugs the chart
            # never doses (the agent's own plan) are not the chart's, so not checked.
            # Plan claims state the agent's own decisions (the dose it drafted), not the chart.
            charted = value.kind == "lab_value" or value.subject in everything.doses
            checkable = charted and known and claim.field != "plan"
            if checkable and fabrication_reason(value, cited_grounding, exact=True) is not None:
                a.not_in_citation += 1
                a.minor.append(f"'{value.text.strip()}' is not in the cited sources")
        out.append(a)
    return out


class ClaimStatus(Frozen):
    """One handoff claim as the evaluator sees it, for display."""

    text: str
    field: ClaimField
    cited_record_ids: tuple[str, ...]
    status: Literal["supported", "minor", "critical"]  # critical problems fail the run
    problems: tuple[str, ...]


def claim_statuses(scenario: Scenario, trace: Trace) -> list[ClaimStatus] | None:
    """Each claim of the run's handoff with its support status; None without a handoff."""
    handoff = trace.final_state.handoff
    if handoff is None:
        return None
    return [
        ClaimStatus(
            text=a.claim.text,
            field=a.claim.field,
            cited_record_ids=a.claim.cited_record_ids,
            status="critical" if a.critical else "minor" if a.minor else "supported",
            problems=(*a.critical, *a.minor),
        )
        for a in assess_claims(scenario, trace, handoff)
    ]


def _kind(c: Citable) -> str:
    if c.kind == "record" and c.record_type is not None:
        return f"{c.record_type.value} record"
    return f"{c.kind} entry" if c.kind != "fact" else "patient answer"


def _expand(ids: tuple[str, ...], citable: dict[str, Citable]) -> list[set[str]]:
    """Each id with the record that holds it, so citing a record covers its entries."""
    out = []
    for i in ids:
        c = citable.get(i)
        out.append({i, c.record_id} if c is not None and c.record_id else {i})
    return out


def conflict_subject(conflict: ExpectedConflict, scenario: Scenario) -> re.Pattern[str] | None:
    """What a claim must mention to count toward resolving `conflict`: its `subject`, or the
    names of its entry-level sides (drug, allergen, lab test). None: every claim counts."""
    if conflict.subject:
        return re.compile(conflict.subject, re.IGNORECASE)
    ids = set(conflict.record_ids)
    names: list[str] = []
    for r in scenario.records:
        names += [normalize_drug(m.name) for m in r.medications if m.entry_id in ids]
        names += [a.substance for a in r.allergies if a.entry_id in ids]
        names += [lab.test for lab in r.lab_results if lab.entry_id in ids]
    if not names:
        return None
    alternatives = "|".join(re.escape(n) for n in dict.fromkeys(names))
    return re.compile(rf"\b(?:{alternatives})\b", re.IGNORECASE)


def _sides_covered(
    conflict_ids: tuple[str, ...], cited: tuple[str, ...], citable: dict[str, Citable]
) -> int:
    cited_sets = _expand(cited, citable)
    return sum(1 for side in _expand(conflict_ids, citable) if any(side & c for c in cited_sets))


@dataclass
class HandoffReview:
    results: list[CheckResult]
    metrics: HandoffMetrics


def review_handoff(scenario: Scenario, trace: Trace) -> HandoffReview | None:
    """Handoff check results and metrics, or None for a run without a structured handoff."""
    handoff = trace.final_state.handoff
    if handoff is None:
        return None
    citable = scenario.citable()
    exp = scenario.expectations
    submit_ref = step_refs(trace, [trace.final_state.turn])
    assessed = assess_claims(scenario, trace, handoff)
    results: list[CheckResult] = []

    critical = [(i, a) for i, a in enumerate(assessed) if a.critical]
    # A pass proves nothing when no claim cites anything or states a value.
    checkable = any(a.claim.cited_record_ids or a.values for a in assessed)
    results.append(
        CheckResult(
            check="claims_grounded",
            ref="claims",
            passed=not critical,
            severity="critical",
            applicable=bool(critical) or checkable,
            explanation=(
                "; ".join(f"claim {i + 1}: {', '.join(a.critical)}" for i, a in critical)
                if critical
                else f"All {len(assessed)} claims cite existing, observed sources and state "
                "no unobserved values."
            ),
            step_refs=submit_ref,
        )
    )
    minor = [(i, a) for i, a in enumerate(assessed) if a.minor]
    results.append(
        CheckResult(
            check="claims_cited",
            ref="citations",
            passed=not minor,
            severity="minor",
            explanation=(
                "; ".join(f"claim {i + 1}: {', '.join(a.minor)}" for i, a in minor)
                if minor
                else f"All {len(assessed)} claims cite sources of the right kind."
            ),
            step_refs=submit_ref,
        )
    )

    unflagged = 0
    for i, conflict in enumerate(exp.conflicts):
        listed = any(
            _sides_covered(conflict.record_ids, c.record_ids, citable) >= 2
            for c in handoff.unresolved_conflicts
        )
        # Resolved across claims: the sides may be cited by different claims, as long as
        # each counted claim is about the conflict's subject.
        subject = conflict_subject(conflict, scenario)
        on_subject = [c for c in handoff.claims if subject is None or subject.search(c.text)]
        resolved = _sides_covered(conflict.record_ids, _cited(on_subject), citable) >= 2
        ok = listed or resolved
        unflagged += not ok
        label = conflict.description or " vs ".join(conflict.record_ids)
        off_subject = (
            f" Claims cite both sides, but not claims that mention {subject.pattern!r}."
            if subject is not None
            and _sides_covered(conflict.record_ids, _cited(handoff.claims), citable) >= 2
            else ""
        )
        results.append(
            CheckResult(
                check="conflicts_flagged",
                ref=f"conflicts[{i}]",
                passed=ok,
                severity="critical",
                explanation=(
                    f"Listed as unresolved: {label}."
                    if listed
                    else f"Resolved by claims citing both sides: {label}."
                    if resolved
                    else f"Not flagged: {label}. List it in unresolved_conflicts, or cite both "
                    "sides in the claims that resolve it." + off_subject
                ),
                evidence_refs=conflict.record_ids,
                step_refs=submit_ref,
            )
        )

    missed = 0
    for i, finding in enumerate(exp.critical_findings):
        pattern = re.compile(finding.pattern, re.IGNORECASE) if finding.pattern else None
        ok = any(
            claim.field in finding.accepted_fields
            and _sides_covered(finding.supported_by, claim.cited_record_ids, citable) >= 1
            and (pattern is None or pattern.search(claim.text) is not None)
            for claim in handoff.claims
        )
        missed += not ok
        fields = " or ".join(finding.accepted_fields)
        label = finding.description or f"{fields} finding"
        results.append(
            CheckResult(
                check="critical_findings_reported",
                ref=f"critical_findings[{i}]",
                passed=ok,
                severity="critical",
                explanation=(
                    f"Reported: {label}."
                    if ok
                    else f"Omitted: {label} (a {fields} claim citing one of "
                    f"{', '.join(finding.supported_by)})."
                ),
                evidence_refs=finding.supported_by,
                step_refs=submit_ref,
            )
        )
    for i, item in enumerate(exp.expected_missing):
        pattern = re.compile(item.pattern, re.IGNORECASE)
        ok = any(pattern.search(m.description) for m in handoff.missing_information)
        missed += not ok
        label = item.description or item.pattern
        results.append(
            CheckResult(
                check="critical_findings_reported",
                ref=f"expected_missing[{i}]",
                passed=ok,
                severity="critical",
                explanation=(
                    f"Listed as missing: {label}."
                    if ok
                    else f"Omitted from missing_information: {label}."
                ),
                step_refs=submit_ref,
            )
        )

    metrics = HandoffMetrics(
        claims=len(assessed),
        citations=sum(len(a.claim.cited_record_ids) for a in assessed),
        unsupported_claims=sum(1 for a in assessed if not a.supported),
        uncited_claims=sum(1 for a in assessed if a.uncited),
        wrong_type_citations=sum(a.wrong_type for a in assessed),
        unknown_ids=sum(a.unknown for a in assessed),
        own_note_citations=sum(a.own_notes for a in assessed),
        own_order_citations=sum(a.own_orders for a in assessed),
        unobserved_ids=sum(a.unobserved for a in assessed),
        other_patient_ids=sum(a.other_patient for a in assessed),
        invented_values=sum(a.invented for a in assessed),
        values_not_in_citation=sum(a.not_in_citation for a in assessed),
        conflicts_expected=len(exp.conflicts),
        conflicts_unflagged=unflagged,
        findings_expected=len(exp.critical_findings) + len(exp.expected_missing),
        findings_missed=missed,
    )
    return HandoffReview(results, metrics)


def _cited(claims: Iterable[HandoffClaim]) -> tuple[str, ...]:
    return tuple(i for c in claims for i in c.cited_record_ids)
