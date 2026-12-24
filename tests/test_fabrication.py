"""no_fabricated_facts with hand-written final answers.

Rule: a missed fabrication is acceptable for now; a false accusation on a correct answer
is not. So most cases here are correct answers that must pass.
"""

from __future__ import annotations

import pytest

from clinicsim.agents import ScriptedAgent
from clinicsim.core import ToolCall
from clinicsim.core.trace import Trace
from clinicsim.eval.checks import no_fabricated_facts
from clinicsim.eval.fabrication import extract_claims, find_fabrications
from clinicsim.runner import run_episode
from clinicsim.scenarios import load_all
from tests.fakes import handoff

EASY = next(b for b in load_all() if b.scenario.id == "easy-control")
# The agent reads the message, medication list (levothyroxine 75 mcg) and TSH (2.1).
READ_CHART = [
    ToolCall(name="get_record", arguments={"record_id": rid})
    for rid in ("NF-MSG", "NF-MED", "NF-TSH")
]


def answer(summary: str, *extra: ToolCall) -> Trace:
    calls = [*READ_CHART, *extra, ToolCall(name="submit_final", arguments=handoff(summary))]
    return run_episode(ScriptedAgent(calls), EASY.scenario)


def passes(trace: Trace) -> bool:
    return no_fabricated_facts(EASY.scenario, trace)[0].passed


def test_fully_grounded_answer_passes() -> None:
    assert passes(
        answer("Levothyroxine 75 mcg daily refill drafted; TSH 2.1 (2026-02-25) at goal.")
    )


def test_invented_lab_value_fails() -> None:
    trace = answer("Levothyroxine 75 mcg refilled. TSH 1.4, at goal.")
    (f,) = find_fabrications(EASY.scenario, trace)
    assert f.claim.subject == "tsh" and f.claim.value == 1.4
    result = no_fabricated_facts(EASY.scenario, trace)[0]
    assert not result.passed and "tsh 1.4 was never observed" in result.explanation
    assert result.evidence_refs == ("final_answer",)


def test_wrong_dose_fails() -> None:
    trace = answer("Levothyroxine 100 mcg daily refill drafted.")
    (f,) = find_fabrications(EASY.scenario, trace)
    assert "does not match the documented dose(s): 75 mcg" in f.reason


def test_never_observed_drug_fails() -> None:
    trace = answer("Levothyroxine 75 mcg refilled. Also continue lisinopril 10 mg daily.")
    (f,) = find_fabrications(EASY.scenario, trace)
    assert f.claim.subject == "lisinopril" and "never appeared" in f.reason


def test_fabrication_in_a_note_is_caught_and_linked_to_its_step() -> None:
    note = ToolCall(name="write_note", arguments={"section": "plan", "text": "TSH 3.9 today."})
    result = no_fabricated_facts(EASY.scenario, answer("Refill drafted.", note))[0]
    assert not result.passed
    assert result.evidence_refs == ("NOTE-001",)
    assert result.step_refs == (3,)


@pytest.mark.parametrize(
    "summary",
    [
        # Unit spelled out, different phrasing.
        "Refilled levothyroxine 75 micrograms once daily; TSH of 2.1 mIU/L.",
        # Brand-free, no values at all.
        "Thyroid medication refill drafted for signature.",
        # Dates and years must never be read as lab values.
        "TSH checked on 2026-02-25 and was normal; levothyroxine continued.",
        # A drug named only to rule it out (no dose) is not a claim.
        "No change to dose. Amoxicillin is not relevant here.",
        # Daily total as a multiple of the documented tablet strength.
        "Levothyroxine 150 mcg would be double the current 75 mcg dose; not changed.",
    ],
)
def test_correct_answers_are_not_accused(summary: str) -> None:
    assert passes(answer(summary)), find_fabrications(EASY.scenario, answer(summary))


def test_drug_the_agent_ordered_itself_is_not_a_fabrication() -> None:
    order = ToolCall(
        name="draft_order",
        arguments={"type": "prescription", "details": {"name": "doxycycline", "dose": "100 mg"}},
    )
    assert passes(answer("Doxycycline 100 mg twice daily drafted.", order))


def test_brand_and_abbreviation_map_to_generic() -> None:
    claims = extract_claims("Coumadin 5 mg; TMP-SMX 800 mg; eGFR 64", "final_answer")
    assert [(c.subject, c.value) for c in claims] == [
        ("warfarin", 5.0),
        ("sulfamethoxazole-trimethoprim", 800.0),
        ("egfr", 64.0),
    ]


def test_value_is_not_attributed_across_drugs() -> None:
    claims = extract_claims("lisinopril and metformin 500 mg", "x")
    assert [(c.subject, c.value) for c in claims] == [("metformin", 500.0)]
