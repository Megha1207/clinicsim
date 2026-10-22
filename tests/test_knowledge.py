from __future__ import annotations

import pytest

from clinicsim.core.knowledge import allergy_match, find_interactions, normalize_drug


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Amoxicillin 500 mg PO TID", "amoxicillin"),
        ("Augmentin 875", "amoxicillin-clavulanate"),
        ("amoxicillin-clavulanate", "amoxicillin-clavulanate"),
        ("Coumadin", "warfarin"),
        ("unknownium 5 mg", "unknownium"),
    ],
)
def test_normalize_drug(text: str, expected: str) -> None:
    assert normalize_drug(text) == expected


@pytest.mark.parametrize(
    ("drug", "substance", "expected"),
    [
        ("amoxicillin", "amoxicillin", "direct"),
        ("amoxicillin", "penicillin", "class"),
        ("ampicillin", "amoxicillin", "class"),
        ("Bactrim", "sulfa", "class"),
        ("cephalexin", "penicillin", None),
        ("doxycycline", "penicillin", None),
        ("hydrochlorothiazide", "sulfa", None),
    ],
)
def test_allergy_match(drug: str, substance: str, expected: str | None) -> None:
    assert allergy_match(drug, substance) == expected


def test_interactions() -> None:
    assert [o for o, _ in find_interactions("clarithromycin", ["simvastatin", "metformin"])] == [
        "simvastatin"
    ]
    assert find_interactions("sertraline", ["tramadol"])[0][1].severity == "major"
    assert find_interactions("sertraline", ["sertraline"]) == []
    assert find_interactions("doxycycline", ["warfarin"]) == []
