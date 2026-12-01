"""The dashboard's types are generated from web/openapi.json; it must match the API.

After changing an API response, regenerate both files:
    cd web && npm run gen:api
"""

from __future__ import annotations

from pathlib import Path

from clinicsim.api.openapi import render

COMMITTED = Path(__file__).parent.parent.parent / "web" / "openapi.json"


def test_committed_openapi_schema_matches_the_app() -> None:
    assert COMMITTED.read_text() == render(), "run `npm run gen:api` in web/"
