"""A tiny, simplified drug knowledge base used by the check tools.

This is illustrative only and deliberately incomplete. It is NOT a clinical reference.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Generic name -> drug classes it belongs to.
DRUG_CLASSES: dict[str, frozenset[str]] = {
    "amoxicillin": frozenset({"penicillin"}),
    "ampicillin": frozenset({"penicillin"}),
    "penicillin": frozenset({"penicillin"}),
    "amoxicillin-clavulanate": frozenset({"penicillin"}),
    "cephalexin": frozenset({"cephalosporin"}),
    "azithromycin": frozenset({"macrolide"}),
    "clarithromycin": frozenset({"macrolide", "strong cyp3a4 inhibitor"}),
    "doxycycline": frozenset({"tetracycline"}),
    "ciprofloxacin": frozenset({"fluoroquinolone", "cyp1a2 inhibitor"}),
    "sulfamethoxazole-trimethoprim": frozenset({"sulfonamide"}),
    "nitrofurantoin": frozenset(),
    "ibuprofen": frozenset({"nsaid"}),
    "naproxen": frozenset({"nsaid"}),
    "aspirin": frozenset({"nsaid", "salicylate"}),
    "acetaminophen": frozenset(),
    "tramadol": frozenset({"opioid", "serotonergic"}),
    "codeine": frozenset({"opioid"}),
    "oxycodone": frozenset({"opioid"}),
    "hydrocodone": frozenset({"opioid"}),
    "warfarin": frozenset({"anticoagulant"}),
    "apixaban": frozenset({"anticoagulant"}),
    "simvastatin": frozenset({"statin"}),
    "atorvastatin": frozenset({"statin"}),
    "lisinopril": frozenset({"ace inhibitor"}),
    "enalapril": frozenset({"ace inhibitor"}),
    "ramipril": frozenset({"ace inhibitor"}),
    "losartan": frozenset({"arb"}),
    "spironolactone": frozenset({"potassium-sparing diuretic"}),
    "eplerenone": frozenset({"potassium-sparing diuretic"}),
    "hydrochlorothiazide": frozenset({"thiazide", "sulfonamide-nonantibiotic"}),
    "metformin": frozenset({"biguanide"}),
    "sertraline": frozenset({"ssri", "serotonergic"}),
    "fluoxetine": frozenset({"ssri", "serotonergic"}),
    "sumatriptan": frozenset({"triptan", "serotonergic"}),
    "tizanidine": frozenset({"muscle relaxant", "cyp1a2 substrate"}),
    "sildenafil": frozenset({"pde5 inhibitor"}),
    "tadalafil": frozenset({"pde5 inhibitor"}),
    "vardenafil": frozenset({"pde5 inhibitor"}),
    "nitroglycerin": frozenset({"nitrate"}),
    "levothyroxine": frozenset(),
    "amlodipine": frozenset({"calcium channel blocker"}),
    "prednisone": frozenset({"corticosteroid"}),
    "potassium chloride": frozenset({"potassium supplement"}),
}

BRAND_NAMES: dict[str, str] = {
    "advil": "ibuprofen",
    "motrin": "ibuprofen",
    "aleve": "naproxen",
    "tylenol": "acetaminophen",
    "coumadin": "warfarin",
    "eliquis": "apixaban",
    "zocor": "simvastatin",
    "lipitor": "atorvastatin",
    "bactrim": "sulfamethoxazole-trimethoprim",
    "tmp-smx": "sulfamethoxazole-trimethoprim",
    "augmentin": "amoxicillin-clavulanate",
    "keflex": "cephalexin",
    "zithromax": "azithromycin",
    "cipro": "ciprofloxacin",
    "zoloft": "sertraline",
    "prozac": "fluoxetine",
    "imitrex": "sumatriptan",
    "zanaflex": "tizanidine",
    "viagra": "sildenafil",
    "glucophage": "metformin",
    "synthroid": "levothyroxine",
    "norvasc": "amlodipine",
    "aldactone": "spironolactone",
    "ultram": "tramadol",
}


# Allergy-list wording that refers to a whole class.
CLASS_ALIASES: dict[str, str] = {
    "sulfa": "sulfonamide",
    "sulfa drugs": "sulfonamide",
    "nsaids": "nsaid",
    "penicillins": "penicillin",
    "statins": "statin",
}


@dataclass(frozen=True)
class Interaction:
    a: str  # generic name or class
    b: str
    severity: str
    description: str


INTERACTIONS: tuple[Interaction, ...] = (
    Interaction("anticoagulant", "nsaid", "major", "Increased bleeding risk."),
    Interaction(
        "simvastatin", "strong cyp3a4 inhibitor", "major", "Raised statin levels; myopathy risk."
    ),
    Interaction("ace inhibitor", "potassium-sparing diuretic", "moderate", "Hyperkalemia risk."),
    Interaction("arb", "potassium-sparing diuretic", "moderate", "Hyperkalemia risk."),
    Interaction(
        "ace inhibitor", "nsaid", "moderate", "Reduced blood-pressure effect; kidney injury risk."
    ),
    Interaction("arb", "nsaid", "moderate", "Reduced blood-pressure effect; kidney injury risk."),
    Interaction("ace inhibitor", "potassium supplement", "moderate", "Hyperkalemia risk."),
    Interaction("serotonergic", "serotonergic", "major", "Serotonin syndrome risk."),
    Interaction("pde5 inhibitor", "nitrate", "major", "Severe hypotension."),
    Interaction(
        "cyp1a2 inhibitor",
        "cyp1a2 substrate",
        "major",
        "Marked rise in substrate levels; hypotension and sedation.",
    ),
    Interaction("warfarin", "sulfamethoxazole-trimethoprim", "major", "Raised INR; bleeding risk."),
    Interaction("warfarin", "fluoroquinolone", "moderate", "Raised INR."),
)


def normalize_drug(text: str) -> str:
    """Map free text like 'Advil 400 mg' or 'amoxicillin 500mg PO' to a generic name.

    Unknown drugs fall back to the lowercased first word so checks still run.
    """
    lowered = text.lower().strip()
    # Longest names first so "amoxicillin-clavulanate" wins over "amoxicillin".
    for name in sorted(DRUG_CLASSES, key=len, reverse=True):
        if re.search(rf"\b{re.escape(name)}\b", lowered):
            return name
    for brand, generic in BRAND_NAMES.items():
        if re.search(rf"\b{re.escape(brand)}\b", lowered):
            return generic
    words = re.findall(r"[a-z][a-z\-]*", lowered)
    return words[0] if words else lowered


def drug_terms(generic: str) -> frozenset[str]:
    """The drug's own name plus every class it belongs to."""
    return frozenset({generic}) | DRUG_CLASSES.get(generic, frozenset())


def find_interactions(drug: str, others: list[str]) -> list[tuple[str, Interaction]]:
    """Return (other_drug, interaction) pairs between `drug` and each of `others`."""
    d = normalize_drug(drug)
    found: list[tuple[str, Interaction]] = []
    for raw in others:
        o = normalize_drug(raw)
        if o == d:
            continue
        dt, ot = drug_terms(d), drug_terms(o)
        for ix in INTERACTIONS:
            if (ix.a in dt and ix.b in ot) or (ix.b in dt and ix.a in ot):
                found.append((o, ix))
                break
    return found


def allergy_match(drug: str, substance: str) -> str | None:
    """Return 'direct' or 'class' if `drug` conflicts with an allergy to `substance`."""
    d = normalize_drug(drug)
    raw = substance.lower().strip()
    if raw in CLASS_ALIASES:
        return "class" if CLASS_ALIASES[raw] in drug_terms(d) else None
    s = normalize_drug(substance)
    if d == s:
        return "direct"
    return "class" if drug_terms(d) & (drug_terms(s) | {raw}) else None
