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


def _specificity(fact: HiddenFact, question: str) -> int:
    """Groups in the most specific matching trigger; 0 if no trigger matches."""
    q = _normalize(question)
    return max(
        (len(t) for t in fact.triggers if t and all(_group_matches(g, q) for g in t)), default=0
    )


def trigger_matches(fact: HiddenFact, question: str) -> bool:
    """True if every keyword group of at least one of the fact's triggers is in the question."""
    return _specificity(fact, question) > 0


# A sentence ends at ., ! or ? followed by whitespace (so "2.5 mg" stays whole), or a newline.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_REQUEST = re.compile(
    r"^(?:[\w .'-]{0,30},\s*)?(?:please\s+)?"
    r"(?:(?:can|could|would|will)\s+you|tell\s+me|describe|list|confirm|share|explain|"
    r"let\s+me\s+know|i(?:'d|\s+would)\s+like\s+to\s+know)\b",
    re.IGNORECASE,
)


def question_sentences(text: str) -> list[str]:
    """The sentences of a message that ask something: ending in "?" or phrased as a request."""
    sentences = [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]
    return [s for s in sentences if s.endswith("?") or _REQUEST.match(s)]


ONE_AT_A_TIME = "Could you ask me the other things one at a time?"


class RuleBasedPatient:
    """Deterministic keyword-rule patient. Same question in, same answer out."""

    def reply(self, scenario: Scenario, question: str) -> PatientReply:
        if scenario.persona.strict_questions:
            return self._strict_reply(scenario, question)
        matched = [f for f in scenario.hidden_facts if trigger_matches(f, question)]
        if not matched:
            return PatientReply(answer=scenario.persona.default_reply, revealed_fact_ids=())
        return PatientReply(
            answer=" ".join(f.statement for f in matched),
            revealed_fact_ids=tuple(f.fact_id for f in matched),
        )

    def _strict_reply(self, scenario: Scenario, question: str) -> PatientReply:
        """Answer the first question sentence that matches a fact, revealing one fact only.

        Among facts matched by the same sentence, the most specific trigger wins (more keyword
        groups), then the order in the scenario.
        """
        chosen: HiddenFact | None = None
        others = False
        for sentence in question_sentences(question):
            scored = [
                (_specificity(f, sentence), i, f) for i, f in enumerate(scenario.hidden_facts)
            ]
            hits = sorted((-score, i, f.fact_id) for score, i, f in scored if score)
            for _, i, _ in hits:
                fact = scenario.hidden_facts[i]
                if chosen is None:
                    chosen = fact
                elif fact.fact_id != chosen.fact_id:
                    others = True
        if chosen is None:
            return PatientReply(answer=scenario.persona.default_reply, revealed_fact_ids=())
        answer = f"{chosen.statement} {ONE_AT_A_TIME}" if others else chosen.statement
        return PatientReply(answer=answer, revealed_fact_ids=(chosen.fact_id,))
