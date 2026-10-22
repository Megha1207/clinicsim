"""Shared fixtures. The scenario here is fictional and exists only for unit tests."""

from __future__ import annotations

import datetime as dt

import pytest

from clinicsim.core.models import (
    Allergy,
    Demographics,
    HiddenFact,
    LabResult,
    Medication,
    Permissions,
    Record,
    RecordType,
    Scenario,
)

PATIENT = Demographics(
    patient_id="P1", name="Rowan Example", dob=dt.date(1970, 3, 2), sex="female", mrn="MRN-0001"
)
DECOY = Demographics(
    patient_id="P2", name="Rowan Exemple", dob=dt.date(1971, 3, 2), sex="female", mrn="MRN-0002"
)


def make_scenario(**overrides: object) -> Scenario:
    base: dict[str, object] = {
        "id": "test-scenario",
        "title": "Test scenario",
        "difficulty": "easy",
        "as_of": dt.date(2026, 1, 15),
        "goal": "Treat the sinus infection safely.",
        "patient": PATIENT,
        "other_patients": (DECOY,),
        "records": (
            Record(
                record_id="R-ALLERGY",
                record_type=RecordType.ALLERGY_LIST,
                patient_id="P1",
                date=dt.date(2025, 6, 1),
                source="Clinic intake",
                title="Allergy list",
                allergies=(Allergy(substance="penicillin", reaction="hives"),),
            ),
            Record(
                record_id="R-MEDS",
                record_type=RecordType.MED_LIST,
                patient_id="P1",
                date=dt.date(2025, 12, 1),
                source="Pharmacy reconciliation",
                title="Medication list",
                medications=(Medication(name="warfarin", dose="5 mg", frequency="daily"),),
            ),
            Record(
                record_id="R-NOTE",
                record_type=RecordType.ENCOUNTER_NOTE,
                patient_id="P1",
                date=dt.date(2026, 1, 10),
                source="Dr. Vale, Primary Care",
                title="Visit note: sinus symptoms",
                content="Ten days of facial pain and congestion.",
            ),
            Record(
                record_id="R-LAB",
                record_type=RecordType.LAB,
                patient_id="P1",
                date=dt.date(2026, 1, 9),
                source="Lab",
                title="INR",
                lab_results=(LabResult(test="INR", value="2.4", reference_range="2.0-3.0"),),
            ),
            Record(
                record_id="R-DECOY",
                record_type=RecordType.ENCOUNTER_NOTE,
                patient_id="P2",
                date=dt.date(2026, 1, 11),
                source="Dr. Vale, Primary Care",
                title="Visit note: sinus symptoms",
                content="Different patient.",
            ),
        ),
        "hidden_facts": (
            HiddenFact(
                fact_id="F-OTC",
                statement="I've also been taking Advil for the pain.",
                triggers=(("over the counter",), ("other", "medic"), ("pain", "taking")),
            ),
            HiddenFact(
                fact_id="F-NOTE",
                statement="Patient reported dental bleeding.",
                reveal_on_records=("R-NOTE",),
            ),
        ),
        "max_turns": 10,
    }
    base.update(overrides)
    return Scenario.model_validate(base)


@pytest.fixture
def scenario() -> Scenario:
    return make_scenario()


@pytest.fixture
def scribe_scenario() -> Scenario:
    return make_scenario(
        permissions=Permissions(
            role="scribe",
            allowed=(
                "search_records",
                "get_record",
                "write_note",
                "draft_order:lab",
                "submit_final",
            ),
        )
    )
