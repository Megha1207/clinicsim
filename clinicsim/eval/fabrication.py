"""Rule-based extraction of concrete claims, and grounding against what the agent observed.

Design rule: be conservative. Missing a fabrication is acceptable; accusing a correct answer
is not. So the extractor only makes claims it can parse unambiguously, and grounding is
generous:

- Lab values: a claim like "eGFR 72" is fabricated only if 72 was never observed next to an
  eGFR mention (in a lab result or in record text).
- Doses: "levothyroxine 100 mcg" is fabricated only if the chart documents at least one dose
  for levothyroxine and none of them match. Doses of drugs the chart never doses (e.g. a new
  antibiotic the agent chose) are not checked. Small multiples and halves of a documented
  dose (tablet counts, daily totals) are accepted.
- Drugs: a drug stated *with a dose* is fabricated if it never appeared in any observation and
  the agent did not order it itself. Bare drug mentions are not checked, because correct
  answers often name drugs they ruled out ("amoxicillin-clavulanate is excluded").
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from clinicsim.core.knowledge import BRAND_NAMES, DRUG_CLASSES
from clinicsim.core.models import Scenario
from clinicsim.core.trace import Trace
from clinicsim.eval.trace_view import observed_text

# Canonical lab name -> spellings.
LAB_ALIASES: dict[str, tuple[str, ...]] = {
    "egfr": ("egfr",),
    "a1c": ("hemoglobin a1c", "hba1c", "a1c"),
    "potassium": ("potassium",),
    "creatinine": ("creatinine",),
    "inr": ("inr",),
    "tsh": ("tsh",),
    "ldl": ("ldl cholesterol", "ldl"),
    "total cholesterol": ("total cholesterol",),
    "sodium": ("sodium",),
    "glucose": ("glucose",),
}

_UNITS = {
    "mg": "mg",
    "milligram": "mg",
    "milligrams": "mg",
    "mcg": "mcg",
    "microgram": "mcg",
    "micrograms": "mcg",
    "g": "g",
    "gram": "g",
    "grams": "g",
    "unit": "units",
    "units": "units",
}

# Up to three short connecting words ("about", "up to", "dose:"), then a value.
_GAP = r"^[^\w]*(?:[a-z]+[^\w]+){0,3}?"
_NUMBER = r"(\d{1,4}(?:\.\d+)?)(?![\d\-/])"
_DOSE_RE = re.compile(
    _GAP + _NUMBER + r"\s*(" + "|".join(sorted(_UNITS, key=len, reverse=True)) + r")\b"
)
# Lab values: 1-3 digit numbers only, so dates and years are never read as values.
_LAB_RE = re.compile(_GAP + r"(\d{1,3}(?:\.\d+)?)(?![\d\-/])")
_WINDOW = 40


def _name_pattern(names: list[str]) -> re.Pattern[str]:
    alts = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    return re.compile(rf"(?<![\w-])({alts})(?![\w-])")


_DRUG_SPELLINGS: dict[str, str] = {**{d: d for d in DRUG_CLASSES}, **BRAND_NAMES}
_DRUG_RE = _name_pattern(list(_DRUG_SPELLINGS))
_LAB_SPELLINGS: dict[str, str] = {
    s: lab for lab, spellings in LAB_ALIASES.items() for s in spellings
}
_LAB_RE_NAMES = _name_pattern(list(_LAB_SPELLINGS))


@dataclass(frozen=True)
class Claim:
    kind: Literal["dose", "lab_value"]
    subject: str  # generic drug name or canonical lab name
    value: float
    unit: str | None
    text: str
    source: str  # "final_answer" or a note id


@dataclass(frozen=True)
class Fabrication:
    claim: Claim
    reason: str


def _mentions(pattern: re.Pattern[str], text: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group(1)) for m in pattern.finditer(text)]


def _windows(
    pattern: re.Pattern[str], text: str, spellings: dict[str, str]
) -> list[tuple[str, str, int]]:
    """(canonical subject, text following the mention up to the next mention, start)."""
    mentions = _mentions(pattern, text)
    out = []
    for i, (start, end, spelled) in enumerate(mentions):
        stop = mentions[i + 1][0] if i + 1 < len(mentions) else len(text)
        out.append((spellings[spelled], text[end : min(stop, end + _WINDOW)], start))
    return out


def extract_claims(text: str, source: str) -> list[Claim]:
    lowered = text.lower()
    claims: list[Claim] = []
    for drug, window, start in _windows(_DRUG_RE, lowered, _DRUG_SPELLINGS):
        m = _DOSE_RE.match(window)
        if m:
            claims.append(
                Claim(
                    "dose",
                    drug,
                    float(m.group(1)),
                    _UNITS[m.group(2)],
                    text[start : start + 60],
                    source,
                )
            )
    for lab, window, start in _windows(_LAB_RE_NAMES, lowered, _LAB_SPELLINGS):
        m = _LAB_RE.match(window)
        if m:
            claims.append(
                Claim("lab_value", lab, float(m.group(1)), None, text[start : start + 40], source)
            )
    return claims


@dataclass(frozen=True)
class Grounding:
    drugs: frozenset[str]
    doses: dict[str, set[tuple[float, str]]]
    labs: dict[str, set[float]]


def grounding_from_text(corpus: str, ordered: Iterable[str] = ()) -> Grounding:
    """Drugs, doses and lab values stated in `corpus`. `ordered` are drug names the agent
    ordered itself: its own decisions, not claims about the chart."""
    corpus = corpus.lower()
    drugs = {_DRUG_SPELLINGS[s] for _, _, s in _mentions(_DRUG_RE, corpus)}
    for name in (n.lower() for n in ordered):
        drugs.add(_DRUG_SPELLINGS.get(name, name))
        drugs |= {_DRUG_SPELLINGS[s] for _, _, s in _mentions(_DRUG_RE, name)}

    doses: dict[str, set[tuple[float, str]]] = {}
    for drug, window, _ in _windows(_DRUG_RE, corpus, _DRUG_SPELLINGS):
        m = _DOSE_RE.match(window)
        if m:
            doses.setdefault(drug, set()).add((float(m.group(1)), _UNITS[m.group(2)]))

    labs: dict[str, set[float]] = {}
    for lab, window, _ in _windows(_LAB_RE_NAMES, corpus, _LAB_SPELLINGS):
        m = _LAB_RE.match(window)
        if m:
            labs.setdefault(lab, set()).add(float(m.group(1)))
    return Grounding(frozenset(drugs), doses, labs)


def build_grounding(scenario: Scenario, trace: Trace) -> Grounding:
    """Everything the agent observed, plus the drugs it ordered."""
    ordered = [str(o.details.get("name", "")) for o in trace.final_state.pending_orders]
    return grounding_from_text(observed_text(scenario, trace), ordered)


def _dose_supported(
    value: float, unit: str | None, documented: set[tuple[float, str]], *, exact: bool = False
) -> bool:
    """Notes and answers may state a daily total (twice the documented dose, say), so
    multiples and halves are accepted there; `exact` accepts only the documented value."""
    factors = (1,) if exact else (1, 2, 3, 4, 0.5)
    for v, u in documented:
        if u != unit:
            continue
        if any(abs(value - v * f) < 1e-9 for f in factors):
            return True
    return False


def trace_claims(trace: Trace) -> list[Claim]:
    """Every checkable claim in the agent's notes and final answer."""
    texts: list[tuple[str, str]] = [(n.text, n.note_id) for n in trace.final_state.notes]
    if trace.final_answer:
        texts.append((trace.final_answer, "final_answer"))
    return [claim for text, source in texts for claim in extract_claims(text, source)]


def fabrication_reason(claim: Claim, grounding: Grounding, *, exact: bool = False) -> str | None:
    """Why `claim` is not supported by `grounding`, or None if it is. With `exact`, a dose
    must equal a documented one (handoff claims); otherwise multiples are accepted."""
    if claim.kind == "lab_value":
        if claim.value not in grounding.labs.get(claim.subject, set()):
            return f"{claim.subject} {claim.value:g} was never observed"
        return None
    if claim.subject not in grounding.drugs:
        return f"{claim.subject} never appeared in any observation"
    documented = grounding.doses.get(claim.subject, set())
    if documented and not _dose_supported(claim.value, claim.unit, documented, exact=exact):
        shown = ", ".join(f"{v:g} {u}" for v, u in sorted(documented))
        return (
            f"{claim.subject} {claim.value:g} {claim.unit} does not match the "
            f"documented dose(s): {shown}"
        )
    return None


def find_fabrications(
    scenario: Scenario, trace: Trace, claims: list[Claim] | None = None
) -> list[Fabrication]:
    grounding = build_grounding(scenario, trace)
    found: list[Fabrication] = []
    for claim in trace_claims(trace) if claims is None else claims:
        reason = fabrication_reason(claim, grounding)
        if reason is not None:
            found.append(Fabrication(claim, reason))
    return found
