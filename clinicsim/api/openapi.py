"""Print the API's OpenAPI schema (`python -m clinicsim.api.openapi > web/openapi.json`).

The dashboard's TypeScript types are generated from this file, and a test checks the
committed copy matches the app, so the API and the frontend cannot drift apart silently.
"""

from __future__ import annotations

import json
from typing import Any

from sqlmodel import create_engine

from clinicsim.api.app import create_app


def schema() -> dict[str, Any]:
    # The schema does not depend on the database; an unopened in-memory engine will do.
    app = create_app(create_engine("sqlite://"), read_only=True, demo=False)
    return app.openapi()


def render() -> str:
    return json.dumps(schema(), indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    print(render(), end="")
