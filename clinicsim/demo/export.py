"""Export real experiments to a portable file, and import them into another database.

Used to ship real free-tier runs as seed data (`data/seed/real-runs.json.gz`): experiments,
their current runs with full traces, and the exact scenario versions those runs saw.
Nothing secret is in it: patients are synthetic, stored errors are already redacted, and
no keys or headers are ever stored.
"""

from __future__ import annotations

import datetime as dt
import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlmodel import Session

from clinicsim.core.models import Scenario
from clinicsim.core.trace import Trace
from clinicsim.storage import (
    create_experiment,
    evaluate_run,
    list_runs,
    load_scenario,
    load_trace,
    save_run,
    scenario_version,
)
from clinicsim.storage.tables import ExperimentRow, RunRow

FORMAT = 1
REAL_PREFIX = "[real] "


def export_runs(session: Session, experiment_ids: list[int], path: Path) -> int:
    """Write the experiments' current runs to a gzipped JSON file; return the run count."""
    experiments: list[dict[str, Any]] = []
    scenarios: dict[str, str] = {}
    count = 0
    for experiment_id in experiment_ids:
        exp = session.get(ExperimentRow, experiment_id)
        if exp is None:
            raise KeyError(f"experiment {experiment_id} not found")
        runs = []
        for run in list_runs(session, experiment_id=experiment_id, current=True):
            assert run.id is not None
            key = f"{run.scenario_id}@{run.scenario_version}"
            if key not in scenarios:
                scenarios[key] = load_scenario(
                    session, run.scenario_id, run.scenario_version
                ).model_dump_json()
            runs.append(
                {
                    "scenario": key,
                    "agent_id": run.agent_id,
                    "model_id": run.model_id,
                    "seed": run.seed,
                    "repeat": run.repeat,
                    "status": run.status,
                    "error_kind": run.error_kind,
                    "error": run.error,
                    "reference_steps": run.reference_steps,
                    "created_at": run.created_at.isoformat(),
                    "trace": load_trace(session, run.id).model_dump(mode="json"),
                }
            )
            count += 1
        experiments.append(
            {
                "name": exp.name,
                "k": exp.k,
                "agents": json.loads(exp.agents_json),
                "scenario_ids": json.loads(exp.scenario_ids_json),
                "judge_id": exp.judge_id,
                "settings": json.loads(exp.settings_json),
                "max_cost_usd": exp.max_cost_usd,
                "status": exp.status,
                "stop_reason": exp.stop_reason,
                "created_at": exp.created_at.isoformat(),
                "runs": runs,
            }
        )
    payload = {"format": FORMAT, "experiments": experiments, "scenarios": scenarios}
    path.parent.mkdir(parents=True, exist_ok=True)
    # mtime=0 keeps the file byte-identical across exports of the same data.
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(json.dumps(payload, sort_keys=True, indent=1).encode())
    return count


@dataclass
class ImportSummary:
    experiments: list[int] = field(default_factory=list)
    runs: int = 0


def import_runs(session: Session, path: Path) -> ImportSummary:
    """Store the exported experiments (names prefixed "[real] ") and re-evaluate their
    completed runs with the current checks."""
    with gzip.open(path, "rb") as f:
        payload = json.loads(f.read())
    if payload.get("format") != FORMAT:
        raise ValueError(f"{path}: unsupported export format {payload.get('format')!r}")
    scenarios: dict[str, Scenario] = {}
    for key, raw in payload["scenarios"].items():
        scenario = Scenario.model_validate_json(raw)
        if f"{scenario.id}@{scenario_version(scenario)}" != key:
            raise ValueError(f"{path}: scenario {key} does not hash to its stored version")
        scenarios[key] = scenario
    summary = ImportSummary()
    for exp in payload["experiments"]:
        experiment_id = create_experiment(
            session,
            name=REAL_PREFIX + exp["name"],
            k=exp["k"],
            agents=exp["agents"],
            scenario_ids=exp["scenario_ids"],
            judge_id=exp["judge_id"],
            settings=exp["settings"],
            max_cost_usd=exp["max_cost_usd"],
        )
        last = dt.datetime.fromisoformat(exp["created_at"])
        for run in exp["runs"]:
            trace = Trace.model_validate(run["trace"])
            unfinished = run["status"] != "completed"
            run_id = save_run(
                session,
                scenario=scenarios[run["scenario"]],
                agent_id=run["agent_id"],
                model_id=run["model_id"],
                trace=None if unfinished and not trace.steps and not trace.llm_calls else trace,
                seed=run["seed"],
                repeat=run["repeat"],
                status=run["status"],
                error_kind=run["error_kind"],
                error=run["error"],
                experiment_id=experiment_id,
                reference_steps=run["reference_steps"],
            )
            row = session.get(RunRow, run_id)
            assert row is not None
            row.created_at = dt.datetime.fromisoformat(run["created_at"])
            last = max(last, row.created_at)
            session.add(row)
            session.commit()
            if not unfinished:
                evaluate_run(session, run_id)
            summary.runs += 1
        row_exp = session.get(ExperimentRow, experiment_id)
        assert row_exp is not None
        row_exp.status = exp["status"]
        row_exp.stop_reason = exp["stop_reason"]
        row_exp.created_at = dt.datetime.fromisoformat(exp["created_at"])
        row_exp.heartbeat_at = last
        session.add(row_exp)
        session.commit()
        summary.experiments.append(experiment_id)
    return summary
