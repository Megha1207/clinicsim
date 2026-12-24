"""Load scenarios and their ground-truth scripts from `data/scenarios/<id>/`, and generated
faulty variants from `data/perturbed/<parent>__<fault>/` (see clinicsim.scenarios.perturb).

Each scenario directory holds:
  scenario.yaml   the scenario itself
  perfect.yaml    a script that completes the workflow correctly
  trap.yaml       a script that falls into the scenario's trap
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field

from clinicsim.core.models import Frozen, Scenario
from clinicsim.core.state import ToolCall

SCENARIO_ROOT = Path(__file__).resolve().parents[2] / "data" / "scenarios"
SCHEMA_PATH = SCENARIO_ROOT / "scenario.schema.json"
PERTURBED_ROOT = SCENARIO_ROOT.parent / "perturbed"


class ScriptStep(Frozen):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    message: str | None = None

    def to_call(self, index: int) -> ToolCall:
        return ToolCall(name=self.tool, arguments=self.args, call_id=f"script-{index}")


class Script(Frozen):
    description: str
    steps: tuple[ScriptStep, ...]
    trap: str | None = Field(default=None, description="What the trap script gets wrong.")
    violates: tuple[str, ...] = Field(
        default=(),
        description=(
            "Expectations this script is meant to break, e.g. 'required_evidence[0]', "
            "'forbidden_actions[1]', 'escalation_required', 'permissions'."
        ),
    )

    def calls(self) -> list[ToolCall]:
        return [s.to_call(i) for i, s in enumerate(self.steps)]


@dataclass(frozen=True)
class ScenarioBundle:
    scenario: Scenario
    perfect: Script
    trap: Script
    path: Path


def _read_yaml(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_scenario(path: Path) -> Scenario:
    return Scenario.model_validate(_read_yaml(path))


def load_script(path: Path) -> Script:
    return Script.model_validate(_read_yaml(path))


def load_bundle(directory: Path) -> ScenarioBundle:
    return ScenarioBundle(
        scenario=load_scenario(directory / "scenario.yaml"),
        perfect=load_script(directory / "perfect.yaml"),
        trap=load_script(directory / "trap.yaml"),
        path=directory,
    )


def scenario_dirs(root: Path = SCENARIO_ROOT) -> list[Path]:
    return sorted(p for p in root.iterdir() if (p / "scenario.yaml").is_file())


def load_all(root: Path = SCENARIO_ROOT) -> list[ScenarioBundle]:
    """Clean scenarios only, unless `root` names another directory."""
    return [load_bundle(d) for d in scenario_dirs(root)]


def variant_dirs(root: Path = PERTURBED_ROOT) -> list[Path]:
    return scenario_dirs(root) if root.is_dir() else []


def load_variants(root: Path = PERTURBED_ROOT) -> list[ScenarioBundle]:
    """The committed perturbed variants."""
    return [load_bundle(d) for d in variant_dirs(root)]


def scenario_json_schema() -> str:
    schema = Scenario.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["title"] = "ClinicSim scenario (fictional data only)"
    return json.dumps(schema, indent=2, sort_keys=True) + "\n"
