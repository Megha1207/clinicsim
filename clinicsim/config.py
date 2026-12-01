"""Runtime settings from environment variables, with an optional `.env` file."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_DATABASE_URL = "sqlite:///clinicsim.db"
DEFAULT_REPORTS_DIR = Path("reports")


def load_dotenv(path: Path = Path(".env")) -> None:
    """Read simple `KEY=VALUE` lines. Variables already set in the environment win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.removeprefix("export ").partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def database_url() -> str:
    return os.environ.get("CLINICSIM_DATABASE_URL", DEFAULT_DATABASE_URL)


def reports_dir() -> Path:
    return Path(os.environ.get("CLINICSIM_REPORTS_DIR", DEFAULT_REPORTS_DIR))


def read_only() -> bool:
    """CLINICSIM_READ_ONLY=1: a read-only deployment (the hosted demo)."""
    return os.environ.get("CLINICSIM_READ_ONLY", "").strip().lower() in ("1", "true", "yes")
