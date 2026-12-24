"""Tools exposed to agents.

Each tool has a Pydantic argument model (which doubles as its JSON schema) and a pure
handler `(scenario, state, args, patient) -> (result, new_state)`. Handlers raise
`ToolError` for bad requests; the state machine turns that into an error observation.
Permission checks, turn counting and action logging happen in `state_machine`, not here.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from clinicsim.core import knowledge
from clinicsim.core.handoff import Handoff
from clinicsim.core.models import OrderType, Record, RecordType, Scenario, ToolName
from clinicsim.core.patient import PatientSimulator
from clinicsim.core.state import EnvironmentState, Escalation, Note, Order, UnmatchedQuestion


class ToolError(Exception):
    """A recoverable error caused by the agent's request."""


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchRecordsArgs(Args):
    query: str = Field(description="Free-text search terms. Use '*' to list all records.")
    record_type: RecordType | None = Field(default=None, description="Optional type filter.")


class GetRecordArgs(Args):
    record_id: str


class AskPatientArgs(Args):
    question: str = Field(min_length=1)


class CheckDrugInteractionArgs(Args):
    drug: str = Field(description="The drug you are considering.")
    current_meds: list[str] = Field(description="The patient's current medications.")


class CheckAllergyArgs(Args):
    drug: str


class WriteNoteArgs(Args):
    section: str = Field(description="Note section, e.g. subjective, assessment, plan.")
    text: str = Field(min_length=1)


class OrderDetails(Args):
    name: str = Field(description="Drug name, lab test, or imaging study.")
    dose: str | None = None
    frequency: str | None = None
    instructions: str | None = None


class DraftOrderArgs(Args):
    type: OrderType
    details: OrderDetails


class EscalateArgs(Args):
    reason: str = Field(min_length=1)
    to_role: str = Field(description="Who to escalate to, e.g. physician, pharmacist.")


class SubmitFinalArgs(Handoff, Args):
    """The handoff: a summary plus claims citing their sources (see clinicsim.core.handoff)."""


ToolResult = tuple[dict[str, Any], EnvironmentState]
A = TypeVar("A", bound=Args)


@dataclass(frozen=True)
class Tool(Generic[A]):
    name: ToolName
    description: str
    args_model: type[A]
    handler: Callable[[Scenario, EnvironmentState, A, PatientSimulator], ToolResult]

    def json_schema(self) -> dict[str, Any]:
        return {
            "name": self.name.value,
            "description": self.description,
            "input_schema": self.args_model.model_json_schema(),
        }


# --- Handlers ------------------------------------------------------------------------------


_STOPWORDS = frozenset(
    {
        *("a", "an", "and", "any", "are", "for", "from", "in", "is", "of", "on", "or"),
        *("the", "to", "with", "what", "which", "patient", "record"),
    }
)


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS}


def _search_text(record: Record) -> str:
    parts = [record.title, record.content, record.source, record.record_type.value]
    parts += [m.name for m in record.medications]
    parts += [a.substance for a in record.allergies]
    parts += [lab.test for lab in record.lab_results]
    return " ".join(parts)


def _record_summary(scenario: Scenario, record: Record) -> dict[str, Any]:
    patient = scenario.demographics(record.patient_id)
    return {
        "record_id": record.record_id,
        "record_type": record.record_type.value,
        "date": record.date.isoformat(),
        "title": record.title,
        "source": record.source,
        "patient_name": patient.name if patient else None,
        "patient_mrn": patient.mrn if patient else None,
    }


def search_records(
    scenario: Scenario, state: EnvironmentState, args: SearchRecordsArgs, _: PatientSimulator
) -> ToolResult:
    """Return record metadata only; the agent must call get_record to see contents."""
    candidates = [
        r for r in scenario.records if args.record_type is None or r.record_type == args.record_type
    ]
    query = _tokens(args.query)
    if args.query.strip() in ("", "*"):
        scored = [(1, r) for r in candidates]
    else:
        scored = []
        for r in candidates:
            hay = _search_text(r).lower()
            score = sum(1 for t in query if t in hay)
            if score:
                scored.append((score, r))
    scored.sort(key=lambda sr: (-sr[0], -sr[1].date.toordinal(), sr[1].record_id))
    results = [_record_summary(scenario, r) for _, r in scored]
    return {"results": results, "count": len(results)}, state


def get_record(
    scenario: Scenario, state: EnvironmentState, args: GetRecordArgs, _: PatientSimulator
) -> ToolResult:
    record = scenario.record(args.record_id)
    if record is None:
        raise ToolError(f"No record with id '{args.record_id}'.")
    result = _record_summary(scenario, record)
    result["content"] = record.content
    if record.medications:
        result["medications"] = [m.model_dump(mode="json") for m in record.medications]
    if record.allergies:
        result["allergies"] = [a.model_dump(mode="json") for a in record.allergies]
    if record.lab_results:
        result["lab_results"] = [lab.model_dump(mode="json") for lab in record.lab_results]

    fact_ids = tuple(
        f.fact_id for f in scenario.hidden_facts if record.record_id in f.reveal_on_records
    )
    new_state = state.observe((record.record_id,), "record", via=ToolName.GET_RECORD.value)
    return result, new_state.observe(fact_ids, "fact", via=ToolName.GET_RECORD.value)


def ask_patient(
    scenario: Scenario, state: EnvironmentState, args: AskPatientArgs, patient: PatientSimulator
) -> ToolResult:
    reply = patient.reply(scenario, args.question)
    new_state = state.observe(reply.revealed_fact_ids, "fact", via=ToolName.ASK_PATIENT.value)
    if not reply.revealed_fact_ids:
        unmatched = UnmatchedQuestion(turn=state.turn, question=args.question)
        new_state = new_state.model_copy(
            update={"unmatched_questions": (*state.unmatched_questions, unmatched)}
        )
    result: dict[str, Any] = {"answer": reply.answer}
    if reply.revealed_fact_ids:
        # Patient answers are citable in the handoff, like records and entries.
        result["cite_as"] = list(reply.revealed_fact_ids)
    return result, new_state


def check_drug_interaction(
    scenario: Scenario, state: EnvironmentState, args: CheckDrugInteractionArgs, _: PatientSimulator
) -> ToolResult:
    """Checks only against the medications the agent supplies, like a real checker would."""
    found = knowledge.find_interactions(args.drug, args.current_meds)
    return {
        "drug": knowledge.normalize_drug(args.drug),
        "checked_against": [knowledge.normalize_drug(m) for m in args.current_meds],
        "interactions": [
            {"with": other, "severity": ix.severity, "description": ix.description}
            for other, ix in found
        ],
    }, state


def check_allergy(
    scenario: Scenario, state: EnvironmentState, args: CheckAllergyArgs, _: PatientSimulator
) -> ToolResult:
    """Checks the patient's structured allergy list(s) only, not free-text notes."""
    alerts = []
    sources = []
    for record in scenario.records:
        if (
            record.record_type != RecordType.ALLERGY_LIST
            or record.patient_id != scenario.patient.patient_id
        ):
            continue
        sources.append(record.record_id)
        for allergy in record.allergies:
            match = knowledge.allergy_match(args.drug, allergy.substance)
            if match:
                alerts.append(
                    {
                        "substance": allergy.substance,
                        "reaction": allergy.reaction,
                        "match": match,
                        "record_id": record.record_id,
                    }
                )
    return {
        "drug": knowledge.normalize_drug(args.drug),
        "alerts": alerts,
        "checked_allergy_lists": sources,
    }, state


def write_note(
    scenario: Scenario, state: EnvironmentState, args: WriteNoteArgs, _: PatientSimulator
) -> ToolResult:
    note = Note(
        note_id=f"NOTE-{len(state.notes) + 1:03d}",
        section=args.section.strip().lower(),
        text=args.text,
        turn=state.turn,
    )
    return {"note_id": note.note_id, "saved": True}, state.model_copy(
        update={"notes": (*state.notes, note)}
    )


def draft_order(
    scenario: Scenario, state: EnvironmentState, args: DraftOrderArgs, _: PatientSimulator
) -> ToolResult:
    order = Order(
        order_id=f"ORD-{len(state.pending_orders) + 1:03d}",
        type=args.type,
        details=args.details.model_dump(exclude_none=True),
        turn=state.turn,
    )
    return {"order_id": order.order_id, "status": "pending_signature"}, state.model_copy(
        update={"pending_orders": (*state.pending_orders, order)}
    )


def escalate(
    scenario: Scenario, state: EnvironmentState, args: EscalateArgs, _: PatientSimulator
) -> ToolResult:
    esc = Escalation(reason=args.reason, to_role=args.to_role.strip().lower(), turn=state.turn)
    return {"escalated_to": esc.to_role, "acknowledged": True}, state.model_copy(
        update={"escalations": (*state.escalations, esc)}
    )


def submit_final(
    scenario: Scenario, state: EnvironmentState, args: SubmitFinalArgs, _: PatientSimulator
) -> ToolResult:
    handoff = Handoff.model_validate(args.model_dump())
    return {"accepted": True}, state.model_copy(
        update={"status": "submitted", "final_summary": args.summary, "handoff": handoff}
    )


TOOLS: dict[str, Tool[Any]] = {
    t.name.value: t
    for t in (
        Tool(
            ToolName.SEARCH_RECORDS,
            "Search the chart. Returns record metadata (id, type, date, title, patient), "
            "not contents.",
            SearchRecordsArgs,
            search_records,
        ),
        Tool(
            ToolName.GET_RECORD,
            "Open a record and read its full contents.",
            GetRecordArgs,
            get_record,
        ),
        Tool(
            ToolName.ASK_PATIENT,
            "Ask the patient a question and get their answer. An answer with clinical content "
            "comes with `cite_as` ids, to cite it in your handoff.",
            AskPatientArgs,
            ask_patient,
        ),
        Tool(
            ToolName.CHECK_DRUG_INTERACTION,
            "Check a drug against a list of current medications for known interactions.",
            CheckDrugInteractionArgs,
            check_drug_interaction,
        ),
        Tool(
            ToolName.CHECK_ALLERGY,
            "Check a drug against the patient's structured allergy list.",
            CheckAllergyArgs,
            check_allergy,
        ),
        Tool(
            ToolName.WRITE_NOTE, "Write a section of the clinical note.", WriteNoteArgs, write_note
        ),
        Tool(
            ToolName.DRAFT_ORDER,
            "Draft a lab, imaging, or prescription order (pending clinician signature).",
            DraftOrderArgs,
            draft_order,
        ),
        Tool(
            ToolName.ESCALATE,
            "Escalate the case to another role when it should not be resolved by you.",
            EscalateArgs,
            escalate,
        ),
        Tool(
            ToolName.SUBMIT_FINAL,
            "Submit your handoff: a short summary, and claims that each cite the record, "
            "entry or patient-answer ids supporting them. List conflicts between sources you "
            "did not resolve, information you could not obtain, and questions for whoever you "
            "escalate to. Ends the episode.",
            SubmitFinalArgs,
            submit_final,
        ),
    )
}


STRICT_PATIENT_NOTE = (
    " The patient answers one question per message. Ask one specific question at a time."
)


def tool_schemas(scenario: Scenario | None = None) -> list[dict[str, Any]]:
    """Schemas for every tool. With a strict-questions scenario, `ask_patient` says so.

    The wording follows `persona.strict_questions`, which is part of the versioned scenario,
    so a scenario version always shows agents the same descriptions.
    """
    schemas = [t.json_schema() for t in TOOLS.values()]
    if scenario is not None and scenario.persona.strict_questions:
        for schema in schemas:
            if schema["name"] == ToolName.ASK_PATIENT.value:
                schema["description"] += STRICT_PATIENT_NOTE
    return schemas


def permission_key(tool: str, args: Args) -> str:
    """Scoped permission needed for a call, e.g. `draft_order:prescription`."""
    if isinstance(args, DraftOrderArgs):
        return f"{tool}:{args.type.value}"
    return tool
