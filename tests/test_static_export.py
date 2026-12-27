"""The static demo export: what the dashboard's static data mode reads instead of the API.
Restricted to the chosen experiments, identical to the API's answers, deterministic, and
refused when it would leak a secret or grow too large."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlmodel import Session, select
from typer.testing import CliRunner

from clinicsim import cli
from clinicsim.api import create_app
from clinicsim.demo import static_export
from clinicsim.demo.seed import EXPERIMENTS, seed
from clinicsim.demo.static_export import ExportError, build, export_static, secret_findings, slug
from clinicsim.scenarios import load_all
from clinicsim.storage import make_engine
from clinicsim.storage.tables import ExperimentRow, RunRow

SMALL = [b for b in load_all() if b.scenario.id in ("easy-control", "renal-crcl-chain")]


@pytest.fixture(scope="module")
def seeded(tmp_path_factory: pytest.TempPathFactory) -> tuple[Engine, list[int]]:
    path = tmp_path_factory.mktemp("db") / "s.db"
    engine = make_engine(f"sqlite:///{path}")
    with Session(engine) as session:
        first = seed(session, bundles=SMALL, k=2)
        # A third experiment, with the same models as the first, that is never exported.
        extra = seed(session, bundles=SMALL, k=1, experiments=EXPERIMENTS[:1])
    experiments = first.experiments + extra.experiments
    assert len(experiments) == 3
    return engine, experiments


def test_the_export_holds_only_the_chosen_experiments(seeded: tuple[Engine, list[int]]) -> None:
    engine, experiments = seeded
    chosen = experiments[:2]
    with Session(engine) as session:
        files = build(session, chosen)
        expected_runs = session.exec(
            select(RunRow.id).where(
                RunRow.experiment_id.in_(chosen),  # type: ignore[union-attr]
                RunRow.superseded_by.is_(None),  # type: ignore[union-attr]
            )
        ).all()
    manifest = json.loads(files["manifest.json"])
    assert manifest["experiments"] == sorted(chosen)
    assert sorted(manifest["files"]) == sorted(files)
    runs = json.loads(files["runs.json"])
    assert sorted(r["run_id"] for r in runs) == sorted(expected_runs)
    assert all(f"runs/{run_id}.json" in files for run_id in expected_runs)
    filters = json.loads(files["filters.json"])
    assert sorted(e["id"] for e in filters["experiments"]) == sorted(chosen)
    assert sorted(e["id"] for e in json.loads(files["experiments.json"])) == sorted(chosen)
    assert {r["experiment_id"] for r in json.loads(files["failures.json"])} <= set(chosen)
    # Every comparison the pages can ask for: both sides by experiment, here.
    for base in chosen:
        for head in chosen:
            for match_on in static_export.MATCH_ON:
                key = slug({"a_experiment_id": base, "b_experiment_id": head, "match_on": match_on})
                assert f"regressions/{key}.json" in files
            assert (
                f"compare/{slug({'a_experiment_id': base, 'b_experiment_id': head})}.json" in files
            )
    assert json.loads(files["meta.json"])["read_only"] is True


def test_the_export_answers_as_the_api_does(seeded: tuple[Engine, list[int]]) -> None:
    engine, experiments = seeded
    chosen = experiments[:2]
    with Session(engine) as session:
        files = build(session, chosen)
    api = TestClient(create_app(engine, read_only=False))
    query = "&".join(f"experiment_id={e}" for e in chosen)

    def same(path: str, url: str) -> None:
        assert json.loads(files[path]) == api.get(url).json(), path

    run_id = json.loads(files["runs.json"])[0]["run_id"]
    same(f"runs/{run_id}.json", f"/api/runs/{run_id}")
    same(f"experiments/{chosen[0]}.json", f"/api/experiments/{chosen[0]}")

    def undated(report: str) -> list[str]:
        return [line for line in report.splitlines() if not line.startswith("- Generated:")]

    report = api.get(f"/api/experiments/{chosen[0]}/report.md").text
    assert undated(files[f"experiments/{chosen[0]}/report.txt"]) == undated(report)
    assert (
        json.loads(files["runs.json"])
        == api.get(f"/api/runs?{query}&order=oldest&limit=500").json()["items"]
    )
    assert (
        json.loads(files["failures.json"])
        == api.get(f"/api/failures?{query}&limit=1000").json()["items"]
    )
    key = slug({"a_experiment_id": chosen[0], "b_experiment_id": chosen[1]})
    same(
        f"compare/{key}.json",
        f"/api/analytics/compare?a_experiment_id={chosen[0]}&b_experiment_id={chosen[1]}",
    )
    key = slug(
        {"a_experiment_id": chosen[0], "b_experiment_id": chosen[1], "match_on": "agent_kind"}
    )
    same(
        f"regressions/{key}.json",
        f"/api/analytics/regressions?a_experiment_id={chosen[0]}&b_experiment_id={chosen[1]}"
        "&match_on=agent_kind",
    )


def test_a_comparison_without_an_experiment_stays_within_the_export(
    seeded: tuple[Engine, list[int]],
) -> None:
    engine, experiments = seeded
    with Session(engine) as session:
        files = build(session, experiments[:1])
        exported = {r["run_id"] for r in json.loads(files["runs.json"])}
        model = json.loads(files["filters.json"])["models"][0]
    comparison = json.loads(files[f"compare/{slug({'a_model': model, 'b_model': model})}.json"])
    assert set(comparison["a"]["run_ids"]) <= exported


def test_export_is_deterministic_and_replaces_an_earlier_one(
    seeded: tuple[Engine, list[int]], tmp_path: Path
) -> None:
    engine, experiments = seeded
    out = tmp_path / "demo-data"
    with Session(engine) as session:
        export_static(session, experiments[:2], out)
        first = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
        export_static(session, experiments[:1], out)
        export_static(session, experiments[:2], out)
    again = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert again == first
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".demo-data-")]


def test_export_refuses_to_replace_a_directory_it_did_not_write(
    seeded: tuple[Engine, list[int]], tmp_path: Path
) -> None:
    engine, experiments = seeded
    (tmp_path / "keep.txt").write_text("mine")
    with Session(engine) as session, pytest.raises(ExportError, match="not empty"):
        export_static(session, experiments[:1], tmp_path)
    assert (tmp_path / "keep.txt").read_text() == "mine"


@pytest.mark.parametrize(
    "text",
    [
        "sk-proj-abcdefghijklmnopqrstuvwxyz012345",
        "AIzaSyA1234567890abcdefghijklmnopqrstu",
        "gsk_abcdefghijklmnopqrstuvwxyz",
        "Authorization: Bearer abcdefghijklmnopqrstuvwx",
        '"api_key": "abcdefghijklmnop"',
        "/Users/someone/clinicsim/data",
    ],
)
def test_secret_scan_finds_key_shaped_strings(text: str) -> None:
    assert secret_findings({"runs/1.json": f'{{"x": "{text}"}}'}, env={})


def test_secret_scan_finds_the_environments_key_values_without_printing_them() -> None:
    env = {"GEMINI_API_KEY": "plain-looking-value-123"}
    found = secret_findings({"a.json": "... plain-looking-value-123 ..."}, env=env)
    assert found == ["a.json: the value of an API key from the environment"]
    assert (
        secret_findings(
            {"a.json": '{"input_tokens": 1200, "check": "no_fabricated_facts"}'}, env=env
        )
        == []
    )


def test_cli_refuses_an_export_with_a_secret_and_writes_nothing(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'c.db'}"
    with Session(make_engine(url)) as session:
        summary = seed(session, bundles=SMALL, k=1)
        experiment_id = summary.experiments[0]
        row = session.exec(select(RunRow).where(RunRow.experiment_id == experiment_id)).first()
        assert row is not None
        row.error = "upstream said: invalid key sk-abcdefghijklmnopqrstuvwx1234"
        session.add(row)
        session.commit()
        other = summary.experiments[1]
        assert session.get(ExperimentRow, other) is not None
    out = tmp_path / "demo-data"
    args = ["export-static", "--db", url, "--out", str(out)]
    result = CliRunner().invoke(cli.app, [*args, "--experiment-id", str(experiment_id)])
    assert result.exit_code == 1
    assert "OpenAI/Anthropic-style key" in result.output
    assert "sk-abc" not in result.output
    assert not out.exists()

    result = CliRunner().invoke(cli.app, [*args, "--experiment-id", str(other)])
    assert result.exit_code == 0, result.output
    assert "No secrets found" in result.output
    assert (out / "manifest.json").is_file()

    result = CliRunner().invoke(cli.app, [*args, "--experiment-id", "999"])
    assert result.exit_code != 0
    assert "999" in result.output


def test_export_refuses_files_over_the_size_limit(
    seeded: tuple[Engine, list[int]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, experiments = seeded
    monkeypatch.setattr(static_export, "MAX_FILE_BYTES", 1000)
    with Session(engine) as session, pytest.raises(ExportError, match="file limit"):
        export_static(session, experiments[:1], tmp_path / "out")
    assert not (tmp_path / "out").exists()
