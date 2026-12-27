"""Export what the dashboard needs for a static, read-only demo (GitHub Pages).

The dashboard's static data mode (`VITE_DATA_MODE=static`) reads these JSON files instead
of calling the API. Responses are built by the same functions the API routes use, but
restricted to the exported experiments, so no other run in the database leaks in:

    manifest.json                 what was exported, and the file list
    meta.json, filters.json, experiments.json, scenarios.json
    runs.json                     every current run's facts (the browser filters and pages)
    runs/<id>.json                one run's detail: trace, evaluation, claims
    failures.json                 every failed check (the browser filters and pages)
    experiments/<id>.json         experiment summary; experiments/<id>/report.txt
    compare/<key>.json            every comparison the Compare page can ask for
    regressions/<key>.json        every regression report the Regressions page can ask for

The runs page's overview charts are computed in the browser from runs.json.

Before anything is written, the output is checked for secrets (key-shaped strings, the
values of API keys in the environment, local paths) and for size; either problem aborts
the export.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from sqlmodel import Session, col, select

from clinicsim.analytics import RunFilter, load_experiment_data, load_run_facts
from clinicsim.analytics.compare import MatchOn, compare, regressions
from clinicsim.analytics.failures import failed_checks
from clinicsim.analytics.summary import summarize_experiment
from clinicsim.api.routes.analytics import Side
from clinicsim.api.routes.experiments import experiment_items
from clinicsim.api.routes.meta import VERSION
from clinicsim.api.routes.runs import run_detail
from clinicsim.api.routes.scenarios import list_scenarios
from clinicsim.api.schemas import FilterOptions, Meta
from clinicsim.eval.models import EVALUATOR_VERSION
from clinicsim.runner.report import render_report
from clinicsim.storage.tables import ExperimentRow

FORMAT = 1
MANIFEST = "manifest.json"
MATCH_ON: tuple[MatchOn, ...] = ("agent", "agent_kind", "scenario")

# Size limits: GitHub Pages sites should stay well under 1 GB; the demo is meant to load
# fast, so the budget is far smaller.
MAX_TOTAL_BYTES = 30 * 1024 * 1024
MAX_FILE_BYTES = 2 * 1024 * 1024

# Environment variables whose values must never appear in the export.
KEY_ENV_VARS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY")
SECRET_PATTERNS = {
    "OpenAI/Anthropic-style key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    "Google API key": re.compile(r"\bAIza[0-9A-Za-z_-]{30,}"),
    "Groq key": re.compile(r"\bgsk_[A-Za-z0-9]{20,}"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    "AWS access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "bearer token": re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]{16,}", re.IGNORECASE),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "key assignment": re.compile(
        r"\b(api[_-]?key|x-goog-api-key|authorization)\b[\"']?\s*[:=]\s*[\"']?[A-Za-z0-9._-]{12,}",
        re.IGNORECASE,
    ),
    "local path": re.compile(r"(/Users/|/home/)[A-Za-z0-9._-]+/|[A-Za-z]:\\\\Users\\\\"),
}


class ExportError(Exception):
    """The export failed a safety or size check; nothing was written."""


@dataclass
class StaticExport:
    out: Path
    experiments: list[int]
    runs: int = 0
    files: int = 0
    total_bytes: int = 0
    largest: list[tuple[str, int]] = field(default_factory=list)


def slug(params: dict[str, str | int | None]) -> str:
    """File key for a query: non-empty parameters sorted by name, `k=v` joined by `&`, every
    character outside [A-Za-z0-9.=_-] replaced by `_`. web/src/api/static.ts does the same."""
    query = "&".join(f"{k}={v}" for k, v in sorted(params.items()) if v not in (None, ""))
    return re.sub(r"[^A-Za-z0-9.=_-]", "_", query.replace("&", "__"))


def _dump(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_dump(v) for v in value]
    return value


def build(session: Session, experiment_ids: list[int]) -> dict[str, str]:
    """Every file of the export, path -> content."""
    ids = sorted(set(experiment_ids))
    rows = session.exec(select(ExperimentRow).where(col(ExperimentRow.id).in_(ids))).all()
    missing = set(ids) - {r.id for r in rows}
    if missing:
        raise KeyError(f"experiment(s) {', '.join(map(str, sorted(missing)))} not found")
    scope = RunFilter(experiment_ids=tuple(ids))
    facts = load_run_facts(session, where=scope)
    files: dict[str, Any] = {}

    experiments = [e for e in experiment_items(session) if e.id in ids]
    models = sorted({f.model_spec or f.model_id for f in facts if f.model_id is not None})
    scenario_ids = sorted({f.scenario_id for f in facts})
    files["meta.json"] = Meta(
        version=VERSION,
        evaluator_version=EVALUATOR_VERSION,
        read_only=True,
        demo=False,
        database="static",
    )
    files["filters.json"] = FilterOptions(
        models=models,
        agents=sorted({f.agent_id for f in facts}),
        scenarios=scenario_ids,
        experiments=experiments,
        statuses=sorted({f.status for f in facts}),
    )
    files["experiments.json"] = experiments
    files["scenarios.json"] = [s for s in list_scenarios(session) if s.id in scenario_ids]
    files["runs.json"] = facts  # oldest first, as load_run_facts returns them
    files["failures.json"] = failed_checks(session, where=scope)  # newest run first

    for fact in facts:
        files[f"runs/{fact.run_id}.json"] = run_detail(fact.run_id, session)
    for experiment_id in ids:
        data = load_experiment_data(session, experiment_id)
        files[f"experiments/{experiment_id}.json"] = summarize_experiment(data)
        # Dated by the experiment's last activity, not the export time, so that exporting
        # unchanged data again writes identical files.
        row = next(r for r in rows if r.id == experiment_id)
        files[f"experiments/{experiment_id}/report.txt"] = render_report(
            data, generated=row.heartbeat_at or row.created_at
        )

    def side(model: str, experiment: int | None) -> Side:
        return Side(model or None, None, experiment, None, None)

    def within(s: Side) -> RunFilter:
        # A side with no experiment means "all runs" in the API; here, all exported runs.
        f = s.filter(None)
        return f if f.experiment_ids else f.model_copy(update={"experiment_ids": tuple(ids)})

    choices: list[int | None] = [None, *ids]
    for a_model, b_model, a_exp, b_exp in itertools.product(
        ["", *models], ["", *models], choices, choices
    ):
        a, b = side(a_model, a_exp), side(b_model, b_exp)
        if a.empty or b.empty:
            continue  # the API answers 422; the page shows the same message
        key = slug(
            {"a_model": a_model, "b_model": b_model, "a_experiment_id": a_exp,
             "b_experiment_id": b_exp}
        )  # fmt: skip
        if f"compare/{key}.json" in files:
            raise ExportError(f"two comparisons share the file key {key}")
        files[f"compare/{key}.json"] = compare(
            load_run_facts(session, where=within(a)),
            load_run_facts(session, where=within(b)),
            a_label=a.label(),
            b_label=b.label(),
        )
    for base, head, match_on in itertools.product(ids, ids, MATCH_ON):
        key = slug({"a_experiment_id": base, "b_experiment_id": head, "match_on": match_on})
        files[f"regressions/{key}.json"] = regressions(
            load_run_facts(session, where=RunFilter(experiment_ids=(base,))),
            load_run_facts(session, where=RunFilter(experiment_ids=(head,))),
            match_on=match_on,
        )

    out: dict[str, str] = {}
    for path, value in files.items():
        if isinstance(value, str):
            out[path] = value
        else:
            out[path] = json.dumps(_dump(value), sort_keys=True, separators=(",", ":"))
    manifest = {
        "format": FORMAT,
        "experiments": ids,
        "runs": len(facts),
        "files": sorted([*out, MANIFEST]),
    }
    out[MANIFEST] = json.dumps(manifest, sort_keys=True, indent=1)
    return out


def secret_findings(files: dict[str, str], env: dict[str, str] | None = None) -> list[str]:
    """`path: what` for every secret-looking string. Values are never included."""
    env = dict(os.environ) if env is None else env
    values = [env[k] for k in KEY_ENV_VARS if len(env.get(k, "")) >= 8]
    home = str(Path.home())
    found = []
    for path, text in sorted(files.items()):
        for name, pattern in SECRET_PATTERNS.items():
            if pattern.search(text):
                found.append(f"{path}: {name}")
        if any(v in text for v in values):
            found.append(f"{path}: the value of an API key from the environment")
        if len(home) > 1 and home in text:
            found.append(f"{path}: the home directory path")
    return found


def size_findings(files: dict[str, str]) -> list[str]:
    sizes = {p: len(t.encode()) for p, t in files.items()}
    problems = [
        f"{p}: {n / 1024 / 1024:.1f} MB, over the {MAX_FILE_BYTES // 1024 // 1024} MB file limit"
        for p, n in sorted(sizes.items())
        if n > MAX_FILE_BYTES
    ]
    total = sum(sizes.values())
    if total > MAX_TOTAL_BYTES:
        problems.append(
            f"total {total / 1024 / 1024:.1f} MB, "
            f"over the {MAX_TOTAL_BYTES // 1024 // 1024} MB limit"
        )
    return problems


def export_static(session: Session, experiment_ids: list[int], out: Path) -> StaticExport:
    """Check and write the export to `out`, replacing an earlier export there."""
    files = build(session, experiment_ids)
    problems = secret_findings(files) + size_findings(files)
    if problems:
        raise ExportError("\n".join(problems))
    if out.exists() and any(out.iterdir()) and not (out / MANIFEST).is_file():
        raise ExportError(f"{out} is not empty and holds no earlier export; refusing to replace it")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".demo-data-", dir=out.parent))
    try:
        for path, text in files.items():
            target = tmp / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        if out.exists():
            shutil.rmtree(out)
        tmp.rename(out)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    sizes = sorted(((p, len(t.encode())) for p, t in files.items()), key=lambda x: -x[1])
    return StaticExport(
        out=out,
        experiments=sorted(set(experiment_ids)),
        runs=json.loads(files[MANIFEST])["runs"],
        files=len(files),
        total_bytes=sum(n for _, n in sizes),
        largest=sizes[:3],
    )
