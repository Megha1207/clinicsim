"""The Markdown report is pinned byte for byte on a fixture experiment.

Regenerate after an intended change with:
    CLINICSIM_UPDATE_GOLDEN=1 uv run pytest tests/test_report_golden.py
and review the diff of tests/golden/report.md.
"""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

from sqlmodel import Session

from clinicsim.runner.report import load_report_data, render_report
from clinicsim.storage import make_engine
from tests.report_fixture import build_experiment

GOLDEN = Path(__file__).parent / "golden" / "report.md"
GENERATED = dt.datetime(2026, 12, 1, 12, 0, tzinfo=dt.UTC)


def test_report_matches_the_golden_file(tmp_path: Path) -> None:
    with Session(make_engine(f"sqlite:///{tmp_path / 'g.db'}")) as session:
        experiment_id = build_experiment(session, variants=True)
        report = render_report(load_report_data(session, experiment_id), generated=GENERATED)
    if os.environ.get("CLINICSIM_UPDATE_GOLDEN"):
        GOLDEN.write_text(report)
    assert report == GOLDEN.read_text()
