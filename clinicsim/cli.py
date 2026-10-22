"""ClinicSim command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
import yaml
from pydantic import ValidationError

from clinicsim.scenarios.loader import (
    SCENARIO_ROOT,
    SCHEMA_PATH,
    load_bundle,
    scenario_dirs,
    scenario_json_schema,
)
from clinicsim.scenarios.validate import validate_bundle

app = typer.Typer(help="ClinicSim: clinical-workflow environment and agent benchmark.")


@app.callback()
def main() -> None:
    """All data is synthetic and fictional. Not a medical product."""


@app.command()
def validate(
    root: Annotated[
        Path, typer.Option(help="Directory containing scenario folders.")
    ] = SCENARIO_ROOT,
) -> None:
    """Validate every scenario and its perfect/trap scripts."""
    failures = 0
    dirs = scenario_dirs(root)
    for directory in dirs:
        try:
            errors = validate_bundle(load_bundle(directory))
        except (ValidationError, yaml.YAMLError, OSError) as exc:
            errors = [str(exc)]
        if errors:
            failures += 1
            typer.secho(f"FAIL {directory.name}", fg=typer.colors.RED)
            for e in errors:
                typer.echo(f"  - {e}")
        else:
            typer.secho(f"ok   {directory.name}", fg=typer.colors.GREEN)

    typer.echo(f"{len(dirs) - failures}/{len(dirs)} scenarios valid")

    schema_stale = root == SCENARIO_ROOT and (
        not SCHEMA_PATH.exists() or SCHEMA_PATH.read_text() != scenario_json_schema()
    )
    if schema_stale:
        typer.secho("scenario.schema.json is out of date: run `clinicsim schema`", fg="red")
    if failures or schema_stale:
        raise typer.Exit(code=1)


@app.command()
def schema(
    output: Annotated[Path, typer.Option(help="Where to write the JSON Schema.")] = SCHEMA_PATH,
) -> None:
    """Write the scenario JSON Schema (generated from the Pydantic models)."""
    output.write_text(scenario_json_schema())
    typer.echo(f"Wrote {output}")


if __name__ == "__main__":
    app()
