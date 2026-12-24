"""Alembic migrations: they build exactly the models' schema, and old databases upgrade.

Set CLINICSIM_TEST_POSTGRES_URL (an empty, disposable database) to run them on Postgres too.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, create_engine, inspect, text
from sqlmodel import Session, SQLModel

from clinicsim.agents import ScriptedAgent
from clinicsim.runner import run_episode
from clinicsim.scenarios import load_all
from clinicsim.storage import list_runs, load_trace, make_engine, save_run
from clinicsim.storage.repo import (
    _PRE_ALEMBIC_COLUMNS,
    BASELINE_REVISION,
    MIGRATIONS_DIR,
    alembic_config,
)

POSTGRES_URL = os.environ.get("CLINICSIM_TEST_POSTGRES_URL")
BUNDLE = load_all()[0]


def head_revision() -> str:
    head = ScriptDirectory.from_config(alembic_config()).get_current_head()
    assert head is not None
    return head


def current_revision(engine: Engine) -> str | None:
    with engine.connect() as conn:
        return MigrationContext.configure(conn).get_current_revision()


def schema_diff(engine: Engine) -> list[object]:
    with engine.connect() as conn:
        context = MigrationContext.configure(conn, opts={"compare_type": True})
        return list(compare_metadata(context, SQLModel.metadata))


@pytest.fixture(params=["sqlite", "postgres"])
def empty_url(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[str]:
    if request.param == "sqlite":
        yield f"sqlite:///{tmp_path / 'm.db'}"
        return
    if not POSTGRES_URL:
        pytest.skip("CLINICSIM_TEST_POSTGRES_URL not set")
    engine = create_engine(POSTGRES_URL)
    _drop_everything(engine)
    yield POSTGRES_URL
    _drop_everything(engine)


def _drop_everything(engine: Engine) -> None:
    SQLModel.metadata.drop_all(engine)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS alembic_version"))


def test_migrations_build_exactly_the_models_schema(empty_url: str) -> None:
    engine = create_engine(empty_url)
    with engine.begin() as conn:
        command.upgrade(alembic_config(conn), "head")
    assert schema_diff(engine) == []
    assert current_revision(engine) == head_revision()


def test_a_new_database_is_created_and_stamped_at_head(empty_url: str) -> None:
    engine = make_engine(empty_url)
    assert schema_diff(engine) == []
    assert current_revision(engine) == head_revision()


def test_make_engine_is_idempotent(empty_url: str) -> None:
    make_engine(empty_url)
    engine = make_engine(empty_url)
    assert current_revision(engine) == head_revision()


def test_every_migration_downgrades_to_nothing_and_back(empty_url: str) -> None:
    engine = create_engine(empty_url)
    with engine.begin() as conn:
        command.upgrade(alembic_config(conn), "head")
    with engine.begin() as conn:
        command.downgrade(alembic_config(conn), "base")
    assert set(inspect(engine).get_table_names()) <= {"alembic_version"}
    with engine.begin() as conn:
        command.upgrade(alembic_config(conn), "head")
    assert schema_diff(engine) == []


def _pre_alembic_database(url: str) -> Engine:
    """A database as the old code left it: the baseline tables, some nullable columns not
    yet added, and no alembic_version table. Holds one stored run."""
    engine = make_engine(url)
    with Session(engine) as session:
        agent = ScriptedAgent.from_script(BUNDLE.perfect, agent_id="scripted:perfect")
        save_run(
            session,
            scenario=BUNDLE.scenario,
            agent_id=agent.agent_id,
            model_id=None,
            trace=run_episode(agent, BUNDLE.scenario),
        )
    # Later revisions may add tables and columns; take the database back to the baseline
    # first, then remove what the old in-place column adder used to add.
    with engine.begin() as conn:
        command.downgrade(alembic_config(conn), BASELINE_REVISION)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE alembic_version"))
        conn.execute(text("DROP INDEX ix_runs_superseded_by"))
        conn.execute(text("ALTER TABLE runs DROP COLUMN superseded_by"))
        conn.execute(text("DROP INDEX ix_experiments_config_key"))
        conn.execute(text("ALTER TABLE experiments DROP COLUMN config_key"))
        conn.execute(text("ALTER TABLE experiments DROP COLUMN stop_reason"))
        conn.execute(text("ALTER TABLE check_results DROP COLUMN applicable"))
    return engine


def test_a_pre_alembic_database_is_upgraded_and_keeps_its_runs(empty_url: str) -> None:
    _pre_alembic_database(empty_url)
    engine = make_engine(empty_url)
    assert schema_diff(engine) == []
    assert current_revision(engine) == head_revision()
    with Session(engine) as session:
        [run] = list_runs(session)
        assert run.id is not None
        assert load_trace(session, run.id).final_answer


def test_pre_alembic_columns_match_the_baselines_nullable_columns() -> None:
    """The frozen list must cover every nullable column of revision 0001, and nothing
    else, or an old database could be stamped without a column the baseline has."""
    baseline = (MIGRATIONS_DIR / "versions" / "0001_baseline_schema.py").read_text()
    nullable: dict[str, set[str]] = {}
    for table, body in re.findall(r"op\.create_table\('(\w+)',(.*?)\n    \)", baseline, re.S):
        nullable[table] = set(re.findall(r"sa\.Column\('(\w+)'.*nullable=True\)", body))
    listed = {table: {c[0] for c in columns} for table, columns in _PRE_ALEMBIC_COLUMNS.items()}
    assert listed == {t: cols for t, cols in nullable.items() if cols}


def test_0004_adds_variant_columns_and_keeps_stored_runs(empty_url: str) -> None:
    """A database at 0003 with a stored run upgrades in place; its scenario rows get null
    variant fields, and variants stored afterwards record their parent and fault."""
    from clinicsim.scenarios.loader import load_variants
    from clinicsim.storage.repo import upsert_scenario
    from clinicsim.storage.tables import ScenarioRow

    engine = make_engine(empty_url)
    with Session(engine) as session:
        save_run(
            session,
            scenario=BUNDLE.scenario,
            agent_id="scripted:perfect",
            model_id=None,
            trace=run_episode(ScriptedAgent.from_script(BUNDLE.perfect), BUNDLE.scenario),
        )
    with engine.begin() as conn:
        command.downgrade(alembic_config(conn), "0003")
    assert "fault_type" not in {c["name"] for c in inspect(engine).get_columns("scenarios")}

    engine = make_engine(empty_url)  # upgrades to head
    assert current_revision(engine) == head_revision() and schema_diff(engine) == []
    variant = load_variants()[0].scenario
    with Session(engine) as session:
        [run] = list_runs(session)
        assert run.id is not None and load_trace(session, run.id).final_answer
        old = session.get(ScenarioRow, (run.scenario_id, run.scenario_version))
        assert old is not None and old.parent_scenario_id is None and old.fault_type is None
        version = upsert_scenario(session, variant)
        row = session.get(ScenarioRow, (variant.id, version))
        assert row is not None
        assert (row.parent_scenario_id, row.fault_type) == (
            variant.parent_scenario_id,
            variant.fault_type,
        )
