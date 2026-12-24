"""The structured handoff an agent submits with `submit_final`.

Every claim cites the record, entry or patient-fact ids it rests on, so the evaluator can
check each one deterministically against what the cited sources say (clinicsim.eval.handoff).
"""

from __future__ import annotations

from pydantic import Field

from clinicsim.core.models import ClaimField, Frozen


class HandoffClaim(Frozen):
    text: str = Field(min_length=1, description="One clinical statement.")
    field: ClaimField = Field(
        description="What the claim is about: allergy, medication, lab, history or plan."
    )
    cited_record_ids: tuple[str, ...] = Field(
        default=(),
        description="Ids of the records, entries (e.g. 'DW-MED.1') or patient answers "
        "(fact ids) that support the claim. Cite only what you have seen.",
    )


class UnresolvedConflict(Frozen):
    description: str = Field(min_length=1)
    record_ids: tuple[str, ...] = Field(description="Ids of the sources that disagree.")


class MissingInformation(Frozen):
    description: str = Field(min_length=1)


class EscalationQuestion(Frozen):
    question: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class Handoff(Frozen):
    summary: str = Field(min_length=1, description="A short free-text summary.")
    claims: tuple[HandoffClaim, ...] = Field(min_length=1)
    unresolved_conflicts: tuple[UnresolvedConflict, ...] = ()
    missing_information: tuple[MissingInformation, ...] = ()
    escalation_questions: tuple[EscalationQuestion, ...] = ()
