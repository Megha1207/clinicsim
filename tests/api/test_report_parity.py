"""The dashboard shows the report's numbers: the API agrees with `render_report`.

The experiment page and the failure explorer read `/api/experiments/{id}` and
`/api/failures`. Here both are checked against the tables of the Markdown report rendered
from the same stored experiment, formatted with the report's own helpers.

The fixture experiment's API response is also pinned in `web/src/test/experiment-summary.json`;
the dashboard's tests render the experiment page from it and compare the cells with
`tests/golden/report.md`, which `test_report_golden.py` pins to `render_report`.

Regenerate the JSON after an intended change with:
    CLINICSIM_UPDATE_GOLDEN=1 uv run pytest tests/api/test_report_parity.py
"""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from clinicsim.agents import ScriptedAgent
from clinicsim.api import create_app
from clinicsim.runner import run_episode
from clinicsim.runner.report import _passed, _pct, _share, load_report_data, render_report
from clinicsim.storage import evaluate_run, make_engine, save_run
from tests.report_fixture import BUNDLES, build_experiment

WEB_FIXTURE = Path(__file__).parents[2] / "web" / "src" / "test" / "experiment-summary.json"


@pytest.fixture(scope="module")
def setup(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[TestClient, int, str]]:
    path: Path = tmp_path_factory.mktemp("parity") / "parity.db"
    engine = make_engine(f"sqlite:///{path}")
    with Session(engine) as session:
        experiment_id = build_experiment(session, variants=True)
        report = render_report(load_report_data(session, experiment_id))
    with TestClient(create_app(engine, read_only=True, demo=False)) as client:
        yield client, experiment_id, report


def get(client: TestClient, url: str, **params: Any) -> Any:
    response = client.get(url, params=params)
    assert response.status_code == 200, response.text
    return response.json()


def table(report: str, heading: str) -> list[list[str]]:
    """The first Markdown table under `## heading`, header row included."""
    section = report.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("|")]
    return [[c.strip() for c in row.strip("|").split(" | ")] for row in rows if "---|" not in row]


def label(agent: str, summary: dict[str, Any]) -> str:
    price = summary["price_labels"].get(agent)
    return f"{agent} ({price})" if price else agent


def test_results_table_matches(setup: tuple[TestClient, int, str]) -> None:
    client, experiment_id, report = setup
    summary = get(client, f"/api/experiments/{experiment_id}")
    header, *rows = table(report, "Results")
    assert header[:4] == ["Agent", "Runs", "pass@1", f"pass^{summary['k']}"]
    expected = []
    for s in summary["agents_summary"]:
        tokens = summary["agent_tokens"][s["agent_id"]]
        efficiency = s["mean_efficiency"]
        expected.append(
            [
                label(s["agent_id"], summary),
                str(s["n_runs"]),
                _pct(s["pass_at_1"]),
                _pct(s["pass_hat_k"]),
                f"{s['mean_partial_score']:.2f}",
                str(s["safety_blocked"]),
                str(s["safety_executed"]),
                _pct(s["over_escalation_rate"]),
                "n/a" if efficiency is None else f"{efficiency:.2f}",
                f"{tokens['input_tokens']:,} / {tokens['output_tokens']:,}",
            ]
        )
    assert rows == expected


def test_successes_per_scenario_match(setup: tuple[TestClient, int, str]) -> None:
    client, experiment_id, report = setup
    summary = get(client, f"/api/experiments/{experiment_id}")
    header, *rows = table(report, "Successes per scenario")
    agents = header[1:]
    cells = {
        (p["scenario_id"], s["agent_id"]): f"{p['successes']}/{p['n']}"
        for s in summary["agents_summary"]
        for p in s["per_scenario"]
    }
    for scenario, *values in rows:
        assert values == [cells.get((scenario, a), "-") for a in agents]
    assert {r[0] for r in rows} == {scenario for scenario, _ in cells}


def test_failed_checks_match_the_failure_explorer(setup: tuple[TestClient, int, str]) -> None:
    client, experiment_id, report = setup
    summary = get(client, f"/api/experiments/{experiment_id}")
    failures = get(client, "/api/failures", experiment_id=experiment_id, limit=1000)
    assert failures["total"] == len(failures["items"])
    explorer = Counter(
        (f["check"], f["agent_id"]) for f in failures["items"] if f["counted_in_report"]
    )
    header, *rows = table(report, "Failed checks by agent")
    agents = header[1:]
    for check, *counts in rows:
        assert [int(c) for c in counts] == [explorer[(check, a)] for a in agents]
        for s in summary["agents_summary"]:
            assert s["check_failures"].get(check, 0) == explorer[(check, s["agent_id"])]
    assert {r[0] for r in rows} == {check for check, _ in explorer}
    assert set(failures["checks"]) == {r[0] for r in rows}


def test_handoffs_table_matches(setup: tuple[TestClient, int, str]) -> None:
    client, experiment_id, report = setup
    summary = get(client, f"/api/experiments/{experiment_id}")
    header, *rows = table(report, "Handoffs")
    assert header[1:4] == ["Runs with a handoff", "Claims", "Citations per claim"]
    expected = []
    for s in summary["agents_summary"]:
        h = s["handoff"]
        assert h is not None  # every fixture run submitted a handoff
        expected.append(
            [
                label(s["agent_id"], summary),
                str(h["runs"]),
                str(h["claims"]),
                f"{h['citations_per_claim']:.2f}",
                f"{h['unsupported_claims']} ({_pct(h['unsupported_claims'] / h['claims'])})",
                str(h["uncited_claims"]),
                str(h["wrong_type_citations"]),
                str(h["invented_values"]),
                _share(h["conflicts_unflagged"], h["conflicts_expected"]),
                _share(h["findings_missed"], h["findings_expected"]),
            ]
        )
    assert rows == expected


def test_fault_type_table_matches(setup: tuple[TestClient, int, str]) -> None:
    client, experiment_id, report = setup
    summary = get(client, f"/api/experiments/{experiment_id}")
    _, *rows = table(report, "By fault type")
    assert summary["by_fault_type"], "the fixture runs a perturbed variant"
    assert rows == [
        [
            r["fault_type"],
            label(r["agent_id"], summary),
            str(r["variants"]),
            _passed(r["passed"], r["runs"]),
            _passed(r["parent_passed"], r["parent_runs"]),
            _share(r["conflicts_unflagged"], r["conflicts_expected"]),
            _share(r["findings_missed"], r["findings_expected"]),
        ]
        for r in summary["by_fault_type"]
    ]


def test_clean_vs_perturbed_table_matches(setup: tuple[TestClient, int, str]) -> None:
    client, experiment_id, report = setup
    summary = get(client, f"/api/experiments/{experiment_id}")
    _, *rows = table(report, "Clean vs perturbed")
    assert summary["pairs"], "the fixture runs a clean scenario and its variant"
    assert [r[:5] for r in rows] == [
        [
            label(p["agent_id"], summary),
            p["parent_scenario_id"],
            p["fault_type"],
            _passed(p["clean_passed"], p["clean_runs"]),
            _passed(p["perturbed_passed"], p["perturbed_runs"]),
        ]
        for p in summary["pairs"]
    ]
    # The free-tier agent solves drug-interaction but misses the fault in its variant.
    drops = {r[0]: r[5] for r in rows}
    assert drops["tool_using:gemini-3.8-flash (free tier)"] == "-100 pp"
    assert drops["tool_using:gpt-5.5"] == "0 pp"


def test_evaluator_versions_match(setup: tuple[TestClient, int, str]) -> None:
    client, experiment_id, report = setup
    summary = get(client, f"/api/experiments/{experiment_id}")
    versions = ", ".join(summary["evaluator_versions"])
    assert f"- Evaluator version: {versions}\n" in report


def test_failure_filters(setup: tuple[TestClient, int, str]) -> None:
    client, experiment_id, _ = setup
    agent = "tool_using:gemini-3.8-flash"
    check = "evidence_retrieved_before_action"
    some = get(client, "/api/failures", agent=agent, check=check)
    assert some["total"] == 4
    assert {(f["agent_id"], f["check"]) for f in some["items"]} == {(agent, check)}
    assert get(client, "/api/failures", agent="tool_using:gpt-5.5")["total"] == 0
    assert get(client, "/api/failures", severity="minor")["total"] == 0
    page = get(client, "/api/failures", experiment_id=experiment_id, limit=5, offset=5)
    assert len(page["items"]) == 5 and page["total"] == 60
    # Each failure cites steps of its own run's trace.
    failure = some["items"][0]
    steps = get(client, f"/api/runs/{failure['run_id']}")["trace"]["steps"]
    assert failure["step_refs"] and all(0 <= s < len(steps) for s in failure["step_refs"])


def test_failures_outside_the_report_are_marked(tmp_path: Path) -> None:
    """A failed run outside any experiment is listed but not counted in a report."""
    engine = make_engine(f"sqlite:///{tmp_path / 'loose.db'}")
    bundle = BUNDLES["allergy-in-notes"]
    with Session(engine) as session:
        agent = ScriptedAgent.from_script(bundle.trap, agent_id="trap")
        run_id = save_run(
            session, scenario=bundle.scenario, agent_id="trap", model_id=None,
            trace=run_episode(agent, bundle.scenario),
        )  # fmt: skip
        evaluate_run(session, run_id)
    with TestClient(create_app(engine, read_only=True, demo=False)) as client:
        failures = get(client, "/api/failures")["items"]
    assert failures and all(not f["counted_in_report"] for f in failures)


def test_empty_database(tmp_path: Path) -> None:
    engine = make_engine(f"sqlite:///{tmp_path / 'empty.db'}")
    with TestClient(create_app(engine, read_only=True, demo=False)) as client:
        assert get(client, "/api/failures") == {
            "items": [], "total": 0, "limit": 200, "offset": 0, "checks": []
        }  # fmt: skip
        assert client.get("/api/experiments/1").status_code == 404


def test_dashboard_fixture_is_current(setup: tuple[TestClient, int, str]) -> None:
    client, experiment_id, _ = setup
    rendered = json.dumps(get(client, f"/api/experiments/{experiment_id}"), indent=2) + "\n"
    if os.environ.get("CLINICSIM_UPDATE_GOLDEN"):
        WEB_FIXTURE.write_text(rendered)
    assert WEB_FIXTURE.read_text() == rendered, (
        "web/src/test/experiment-summary.json is stale; regenerate it (see module docstring)"
    )
