"""The entrypoint's project in SQL: calculation_entrypoints' expression index and entry_project_column."""

from __future__ import annotations

from sqlalchemy import text
from sqlmodel import Session, SQLModel, create_engine, select

import autodft.models  # noqa: F401 - registers every table
from autodft import accounts
from autodft.db import _migrate_sqlite_schema
from autodft.models import CalculationEntrypoint
from autodft.models.entrypoint import entry_project_column

INDEX = "ix_calculation_entrypoints_project"


def _database(tmp_path):
    """Tables without the index, holding entrypoints with every kind of metadata."""
    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    SQLModel.metadata.create_all(engine)
    with engine.begin() as conn:
        for metadata in ('{"project_name": "a/p"}', '{"project_name": "a/q"}', '{"project_name": "a/p", "x": 1}',
                         "not json", "[1]", '{"project_name": 5}', "{}", ""):
            conn.execute(text("INSERT INTO calculation_entrypoints (smiles, request_metadata, priority, time_created) "
                              "VALUES ('C', :m, 10, '2026-01-01')"), {"m": metadata})
    return engine


def _indexes(engine) -> set[str]:
    with engine.connect() as conn:
        return {row[1] for row in conn.execute(text("PRAGMA index_list(calculation_entrypoints)"))}


def test_an_existing_database_gets_the_index(tmp_path):
    engine = _database(tmp_path)
    assert INDEX not in _indexes(engine)
    _migrate_sqlite_schema(engine)
    _migrate_sqlite_schema(engine)  # idempotent
    assert INDEX in _indexes(engine)


def test_the_project_query_uses_the_index_and_matches_entry_project(tmp_path):
    engine = _database(tmp_path)
    _migrate_sqlite_schema(engine)
    statement = select(CalculationEntrypoint.id).where(entry_project_column() == "a/p")
    with Session(engine) as session:
        sql = str(statement.compile(engine, compile_kwargs={"literal_binds": True}))
        plan = " ".join(str(row) for row in session.connection().execute(text(f"EXPLAIN QUERY PLAN {sql}")))
        assert INDEX in plan
        entries = session.exec(select(CalculationEntrypoint)).all()
        for name in ("a/p", "a/q", "a/none"):
            found = session.exec(select(CalculationEntrypoint.id).where(entry_project_column() == name)).all()
            assert sorted(found) == sorted(e.id for e in entries if accounts.entry_project(e) == name)
        assert len(found) == 0 and len(session.exec(statement).all()) == 2
