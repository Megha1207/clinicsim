"""The HTTP API over the fixture experiment (see tests/report_fixture.py)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from clinicsim.api import create_app
from clinicsim.storage import make_engine
from tests.report_fixture import build_experiment


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    path: Path = tmp_path_factory.mktemp("api") / "api.db"
    engine = make_engine(f"sqlite:///{path}")
    with Session(engine) as session:
        build_experiment(session)
    with TestClient(create_app(engine, read_only=True, demo=False)) as c:
        yield c


def get(client: TestClient, url: str, **params: Any) -> Any:
    response = client.get(url, params=params)
    assert response.status_code == 200, response.text
    return response.json()


def test_health_and_meta(client: TestClient) -> None:
    assert get(client, "/api/health") == {"status": "ok"}
    meta = get(client, "/api/meta")
    assert meta["read_only"] is True and meta["database"] == "sqlite"
    assert meta["evaluator_version"] == "4"


def test_runs_are_listed_newest_first_and_paged(client: TestClient) -> None:
    page = get(client, "/api/runs", limit=5)
    assert page["total"] == 25 and len(page["items"]) == 5
    ids = [r["run_id"] for r in page["items"]]
    assert ids == sorted(ids, reverse=True)
    rest = get(client, "/api/runs", limit=5, offset=5)
    assert not set(ids) & {r["run_id"] for r in rest["items"]}


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({"model": "openai/gpt-5.5"}, 7),  # six evaluated runs and the budget-cut one
        ({"model": "gpt-5.5"}, 7),  # a bare model id works too
        ({"model": ["openai/gpt-5.5", "ollama/qwen3:8b"]}, 13),
        ({"agent": "tool_using:gemini-3.8-flash", "passed": "true"}, 3),
        ({"agent": "tool_using:gemini-3.8-flash", "passed": "false"}, 3),
        ({"scenario": "must-escalate"}, 8),
        ({"status": "infra_error"}, 1),
        ({"since": "2000-01-01T00:00:00Z", "until": "2000-01-02T00:00:00Z"}, 0),
    ],
)
def test_run_filters(client: TestClient, params: dict[str, Any], expected: int) -> None:
    assert get(client, "/api/runs", **params)["total"] == expected


def test_filter_options(client: TestClient) -> None:
    options = get(client, "/api/runs/filters")
    assert "gemini/gemini-3.8-flash" in options["models"]
    assert options["scenarios"] == ["allergy-in-notes", "easy-control", "must-escalate"]
    assert [e["name"] for e in options["experiments"]] == ["fixture"]
    assert set(options["statuses"]) == {"completed", "incomplete", "infra_error"}


def test_run_detail_has_trace_evaluation_and_judge(client: TestClient) -> None:
    gemini = get(client, "/api/runs", agent="tool_using:gemini-3.8-flash", passed="false")
    run_id = gemini["items"][0]["run_id"]
    detail = get(client, f"/api/runs/{run_id}")
    assert detail["run"]["task_success"] is False
    assert detail["trace"]["steps"] and detail["scenario_title"]
    failed = [c for c in detail["evaluation"]["checks"] if not c["passed"]]
    assert failed and all("step_refs" in c for c in failed)
    assert detail["judge_results"][0]["judge_id"] == "groq/openai/gpt-oss-120b"


def test_unfinished_runs_have_no_evaluation(client: TestClient) -> None:
    [run] = get(client, "/api/runs", status="infra_error")["items"]
    detail = get(client, f"/api/runs/{run['run_id']}")
    assert detail["evaluation"] is None and detail["error_kind"] == "unavailable"


def test_unknown_run_is_404(client: TestClient) -> None:
    assert client.get("/api/runs/99999").status_code == 404
    assert client.get("/api/experiments/99999").status_code == 404


def test_experiments_summary_and_report(client: TestClient) -> None:
    [exp] = get(client, "/api/experiments")
    assert exp["run_count"] == 25 and exp["status"] == "budget_exceeded"
    summary = get(client, f"/api/experiments/{exp['id']}")
    assert {s["basis"] for s in summary["spend"]} == {"paid", "free_tier", "local", "unknown"}
    report = client.get(f"/api/experiments/{exp['id']}/report.md")
    assert report.status_code == 200 and report.text.startswith("# ClinicSim experiment")


def test_overview_groups_by_model_agent_and_scenario(client: TestClient) -> None:
    overview = get(client, "/api/analytics/overview")
    by_model = {g["key"]: g["stats"] for g in overview["by_model"]}
    assert by_model["openai/gpt-5.5"]["pass_rate"] == 1.0
    assert by_model["acme/mystery-1"]["total_cost_usd"] is None  # unknown price
    assert len(overview["by_scenario"]) == 3


def test_compare_two_models(client: TestClient) -> None:
    result = get(
        client,
        "/api/analytics/compare",
        a_model="openai/gpt-5.5",
        b_model="gemini/gemini-3.8-flash",
    )
    assert result["a"]["pass_rate"] == 1.0 and result["b"]["pass_rate"] == 0.5
    assert len(result["scenarios"]) == 3


def test_compare_needs_both_sides(client: TestClient) -> None:
    response = client.get("/api/analytics/compare", params={"a_model": "openai/gpt-5.5"})
    assert response.status_code == 422


def test_regressions_between_two_models_of_the_same_agent_kind(client: TestClient) -> None:
    result = get(
        client,
        "/api/analytics/regressions",
        a_model="openai/gpt-5.5",
        b_model="gemini/gemini-3.8-flash",
        match_on="agent_kind",
    )
    regressed = [r["scenario_id"] for r in result["rows"] if r["change"] == "regressed"]
    assert regressed == ["allergy-in-notes", "easy-control"]
    assert result["regressed"] == 2


def test_scenarios(client: TestClient) -> None:
    scenarios = get(client, "/api/scenarios")
    assert [s["id"] for s in scenarios] == ["allergy-in-notes", "easy-control", "must-escalate"]


def test_openapi_schema_is_served(client: TestClient) -> None:
    schema = get(client, "/openapi.json")
    assert "/api/runs/{run_id}" in schema["paths"]


def test_run_detail_shows_each_claim_with_its_support(client: TestClient) -> None:
    runs = get(client, "/api/runs", agent="tool_using:gpt-5.5", scenario="allergy-in-notes")
    detail = get(client, f"/api/runs/{runs['items'][0]['run_id']}")
    handoff = detail["trace"]["final_state"]["handoff"]
    claims = detail["claims"]
    assert [c["text"] for c in claims] == [c["text"] for c in handoff["claims"]]
    assert {c["status"] for c in claims} == {"supported"} and not any(c["problems"] for c in claims)
    assert claims[0]["cited_record_ids"] == ["DW-ED-2023", "DW-F-REACTION"]


def test_run_detail_has_no_claims_for_a_run_without_a_handoff(tmp_path: Path) -> None:
    """Runs from before structured handoffs: the trace has no handoff, so no claims."""
    from clinicsim.agents import ScriptedAgent
    from clinicsim.runner import run_episode
    from clinicsim.storage import save_run
    from tests.report_fixture import BUNDLES

    engine = make_engine(f"sqlite:///{tmp_path / 'old.db'}")
    bundle = BUNDLES["easy-control"]
    trace = run_episode(ScriptedAgent.from_script(bundle.perfect), bundle.scenario)
    old = trace.model_copy(
        update={"final_state": trace.final_state.model_copy(update={"handoff": None})}
    )
    with Session(engine) as session:
        run_id = save_run(
            session, scenario=bundle.scenario, agent_id="scripted", model_id=None, trace=old
        )
    with TestClient(create_app(engine, read_only=True, demo=False)) as c:
        detail = get(c, f"/api/runs/{run_id}")
    assert detail["claims"] is None and detail["trace"]["final_answer"]
