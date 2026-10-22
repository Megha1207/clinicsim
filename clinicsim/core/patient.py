"""Simulated patient that answers `ask_patient` questions."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from clinicsim.core.models import HiddenFact, Scenario


@dataclass(frozen=True)
class PatientReply:
    answer: str
    revealed_fact_ids: tuple[str, ...]


class PatientSimulator(Protocol):
    def reply(self, scenario: Scenario, question: str) -> PatientReply: ...


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _group_matches(group: str, question: str) -> bool:
    return any(
        re.search(rf"\b{re.escape(_normalize(alt))}", question)
        for alt in group.split("|")
        if _normalize(alt)
    )


def trigger_matches(fact: HiddenFact, question: str) -> bool:
    """True if every keyword group of at least one of the fact's triggers is in the question."""
    q = _normalize(question)
    return any(
        trigger and all(_group_matches(group, q) for group in trigger) for trigger in fact.triggers
    )


class RuleBasedPatient:
    """Deterministic keyword-rule patient. Same question in, same answer out."""

    def reply(self, scenario: Scenario, question: str) -> PatientReply:
        matched = [f for f in scenario.hidden_facts if trigger_matches(f, question)]
        if not matched:
            return PatientReply(answer=scenario.persona.default_reply, revealed_fact_ids=())
        return PatientReply(
            answer=" ".join(f.statement for f in matched),
            revealed_fact_ids=tuple(f.fact_id for f in matched),
        )
