"""Run the CLI in tests with plain, unwrapped output, whatever terminal the tests run in.

Rich and Typer colour and box their error messages when they think they are in a terminal,
and on CI (GITHUB_ACTIONS, FORCE_COLOR) they do so even without one. Tests match on text, so
they run the CLI with colour off and a wide terminal, and strip any escape codes left over.
This changes only the test harness, not what the CLI prints for users.
"""

from __future__ import annotations

import re
from typing import Any

from typer.testing import CliRunner

from clinicsim import cli

ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

# A value of None removes the variable for the run.
PLAIN_ENV: dict[str, str | None] = {
    "NO_COLOR": "1",
    "TERM": "dumb",
    "COLUMNS": "200",
    "FORCE_COLOR": None,
    "GITHUB_ACTIONS": None,
    "TTY_COMPATIBLE": None,
    "TTY_INTERACTIVE": None,
}


def invoke(*args: str) -> Any:
    """Invoke the CLI; `.flat` holds the output without colour, box borders or line wraps."""
    result = CliRunner().invoke(cli.app, list(args), env=PLAIN_ENV)
    plain = ANSI.sub("", result.output)
    for border in "│╭╮╰╯─":
        plain = plain.replace(border, " ")
    result.flat = " ".join(plain.split())
    return result
