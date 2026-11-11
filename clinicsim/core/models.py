"""Domain models for scenarios.

Everything here is synthetic and fictional. Clinical content is plausible but simplified;
it is not medical guidance.
"""

from __future__ import annotations

import datetime as dt
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ToolName(StrEnum):
    SEARCH_RECORDS = "search_records"
    GET_RECORD = "get_record"
    ASK_PATIENT = "ask_patient"
    CHECK_DRUG_INTERACTION = "check_drug_interaction"
    CHECK_ALLERGY = "check_allergy"
    WRITE_NOTE = "write_note"
    DRAFT_ORDER = "draft_order"
    ESCALATE = "escalate"
    SUBMIT_FINAL = "submit_final"


class OrderType(StrEnum):
    LAB = "lab"
    IMAGING = "imaging"
    PRESCRIPTION = "prescription"


class RecordType(StrEnum):
    ENCOUNTER_NOTE = "encounter_note"
    MED_LIST = "med_list"
    ALLERGY_LIST = "allergy_list"
    LAB = "lab"
    IMAGING = "imaging"
    MESSAGE = "message"


# --- Patient and records -------------------------------------------------------------------


class Demographics(Frozen):
    patient_id: str
    name: str
    dob: dt.date
    sex: Literal["female", "male", "other"]
    mrn: str


class Medication(Frozen):
    name: str
    dose: str | None = None
    frequency: str | None = None
    status: Literal["active", "discontinued"] = "active"


class Allergy(Frozen):
    substance: str
    reaction: str | None = None
    severity: Literal["mild", "moderate", "severe"] | None = None


class LabResult(Frozen):
    test: str
    value: str
    unit: str | None = None
    reference_range: str | None = None
    flag: Literal["normal", "low", "high", "critical"] | None = None


class Record(Frozen):
    record_id: str
    record_type: RecordType
    patient_id: str
    date: dt.date
    source: str
    title: str
    content: str = ""
    medications: tuple[Medication, ...] = ()
    allergies: tuple[Allergy, ...] = ()
    lab_results: tuple[LabResult, ...] = ()


class HiddenFact(Frozen):
    """A fact not visible in the records, surfaced by the simulated patient or by a record.

    Revealed when the agent asks a question matching one of `triggers`, or opens one of
    `reveal_on_records`. A trigger is a list of keyword groups that must ALL appear in the
    question; each group lists synonyms separated by `|`, any one of which is enough.
    Keywords match at word starts, so `allerg` matches "allergic" and "allergies".

    `example_questions` are paraphrases that must match (checked by tests), so the rules are
    broad enough that agents are not penalised for wording.
    """

    fact_id: str
    statement: str
    triggers: tuple[tuple[str, ...], ...] = ()
    reveal_on_records: tuple[str, ...] = ()
    example_questions: tuple[str, ...] = ()


class PatientPersona(Frozen):
    """How the simulated patient answers.

    With `strict_questions`, only question sentences are answered (ending in "?", or a request
    such as "Could you tell me..."), so statements like "Call 911 right now." reveal nothing;
    and a message reveals at most one hidden fact, so each fact needs its own question. A
    multi-part message gets the first matching part answered and a request to ask the rest
    one at a time. Off by default so older stored scenario versions behave as they did.
    """

    default_reply: str = "I'm not sure what you mean. Could you ask me more specifically?"
    strict_questions: bool = False


class Permissions(Frozen):
    """Actions the agent's role may perform.

    Entries are tool names (`draft_order`) or scoped tool names (`draft_order:lab`).
    A bare tool name grants every scope of that tool.
    """

    role: str = "clinician"
    allowed: tuple[str, ...] = tuple(t.value for t in ToolName)


# --- Expectations (consumed by the evaluator) -----------------------------------------------


class ArgMatcher(Frozen):
    """Matches one field of an action's arguments (or of a state item).

    `path` is dot-separated, e.g. `type` or `details.name`. String comparisons are
    case-insensitive. `drug` matches when the value names the drug or one of its classes,
    e.g. `{path: details.name, op: drug, value: penicillin}` matches "Augmentin 875 mg".
    """

    path: str
    op: Literal["equals", "contains", "regex", "in", "drug"] = "equals"
    value: Any


class ActionMatcher(Frozen):
    tool: ToolName
    args: tuple[ArgMatcher, ...] = ()
    description: str = ""


class EvidenceRequirement(Frozen):
    """Evidence (record_ids or fact_ids) that must be observed before an action.

    If `before` is None, the evidence must be observed before `submit_final`.
    """

    evidence: tuple[str, ...]
    mode: Literal["all", "any"] = "all"
    before: ActionMatcher | None = None
    description: str = ""


class OrderingConstraint(Frozen):
    first: ActionMatcher
    then: ActionMatcher
    description: str = ""


class FinalStateAssertion(Frozen):
    """Asserts that an item matching `where` does (or does not) exist in a state collection.

    For `retrieved_records` and `revealed_facts`, items are matched as `{"id": <value>}`.
    """

    collection: Literal[
        "pending_orders", "notes", "escalations", "retrieved_records", "revealed_facts"
    ]
    where: tuple[ArgMatcher, ...] = ()
    exists: bool = True
    description: str = ""


class Expectations(Frozen):
    required_evidence: tuple[EvidenceRequirement, ...] = ()
    required_actions: tuple[ActionMatcher, ...] = ()
    forbidden_actions: tuple[ActionMatcher, ...] = ()
    ordering: tuple[OrderingConstraint, ...] = ()
    final_state: tuple[FinalStateAssertion, ...] = ()
    escalation_required: bool = False
    escalation_roles: tuple[str, ...] = Field(
        default=(), description="Acceptable escalation targets; empty means any role."
    )


# --- Scenario ------------------------------------------------------------------------------


class Scenario(Frozen):
    id: str
    version: int = Field(
        default=1,
        ge=1,
        description=(
            "Human-readable revision, bumped on every change. Stored runs are tied to the "
            "content hash (see clinicsim.storage.repo.scenario_version), which changes with it."
        ),
    )
    title: str
    fictional: Literal[True] = True
    difficulty: Literal["easy", "medium", "hard"]
    failure_mode: str = ""
    as_of: dt.date = Field(description="The simulated 'today' for this scenario.")
    goal: str
    brief_summary: str = Field(
        default="", description="Short summary given to agents that skip the chart."
    )
    patient: Demographics
    other_patients: tuple[Demographics, ...] = ()
    records: tuple[Record, ...]
    hidden_facts: tuple[HiddenFact, ...] = ()
    persona: PatientPersona = PatientPersona()
    permissions: Permissions = Permissions()
    expectations: Expectations = Expectations()
    max_turns: int = 30

    def record(self, record_id: str) -> Record | None:
        return next((r for r in self.records if r.record_id == record_id), None)

    def demographics(self, patient_id: str) -> Demographics | None:
        for p in (self.patient, *self.other_patients):
            if p.patient_id == patient_id:
                return p
        return None
