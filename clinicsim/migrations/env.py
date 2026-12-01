"""Alembic environment.

`make_engine` runs migrations in-process and hands its connection over through
`config.attributes["connection"]`. Run from the command line (`uv run alembic ...`), the
database URL comes from $CLINICSIM_DATABASE_URL (or the local SQLite default).
"""

from __future__ import annotations

from alembic import context
from sqlalchemy import Connection, create_engine
from sqlmodel import SQLModel

import clinicsim.storage.tables  # noqa: F401  (registers the tables on SQLModel.metadata)
from clinicsim.config import database_url, load_dotenv

target_metadata = SQLModel.metadata


def _configure(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        # SQLite cannot ALTER most things in place; batch mode rebuilds the table instead.
        render_as_batch=connection.dialect.name == "sqlite",
        compare_type=True,
    )


def run_migrations() -> None:
    connection = context.config.attributes.get("connection")
    if connection is not None:
        _configure(connection)
        with context.begin_transaction():
            context.run_migrations()
        return
    load_dotenv()
    engine = create_engine(database_url())
    with engine.connect() as conn:
        _configure(conn)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    raise SystemExit("offline (--sql) migrations are not supported; run against a database")
run_migrations()
