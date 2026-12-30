"""The ad-hoc SQLite migration drops the old priority columns and their indexes."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import text
from sqlmodel import SQLModel, create_engine

import autodft.models  # noqa: F401 - registers every table
from autodft.db import _migrate_sqlite_schema


def _old_database(tmp_path: Path):
    """Today's tables plus the priority columns and indexes an older release made."""
    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    SQLModel.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text("DROP INDEX IF EXISTS ix_calculation_entrypoints_queue"))
        for table in ("molecules", "calculation_entrypoints"):
            conn.execute(text(f"ALTER TABLE {table} ADD COLUMN priority INTEGER NOT NULL DEFAULT 10"))
        conn.execute(text("CREATE INDEX ix_molecules_priority ON molecules(priority)"))
        conn.execute(text("CREATE INDEX ix_calculation_entrypoints_queue "
                          "ON calculation_entrypoints(time_started, priority, time_created)"))
        conn.execute(text("INSERT INTO molecules (smiles, project_name, archived, created_at, priority)"
                          " VALUES ('C', 'p', 0, '2026-01-01', 7)"))
        conn.execute(text("INSERT INTO calculation_entrypoints (smiles, request_metadata, time_created, priority)"
                          " VALUES ('CC', '{}', '2026-01-01', 7)"))
    return engine


def _schema(engine) -> dict:
    with engine.connect() as conn:
        def columns(table):
            return {row[1] for row in conn.execute(text(f"PRAGMA table_info({table})"))}

        def index(name):
            return [row[2] for row in conn.execute(text(f"PRAGMA index_info({name})"))]

        return {"molecules": columns("molecules"), "entrypoints": columns("calculation_entrypoints"),
                "indexes": {row[0] for row in conn.execute(text("SELECT name FROM sqlite_master WHERE type='index'"))},
                "queue": index("ix_calculation_entrypoints_queue"),
                "rows": (conn.execute(text("SELECT smiles FROM molecules")).all(),
                         conn.execute(text("SELECT smiles FROM calculation_entrypoints")).all())}


def test_the_priority_columns_and_indexes_are_dropped_idempotently(tmp_path: Path):
    engine = _old_database(tmp_path)
    _migrate_sqlite_schema(engine)
    first = _schema(engine)
    assert "priority" not in first["molecules"] and "priority" not in first["entrypoints"]
    assert "ix_molecules_priority" not in first["indexes"]
    assert first["queue"] == ["time_started", "time_created"]
    assert first["rows"] == ([("C",)], [("CC",)])
    _migrate_sqlite_schema(engine)
    assert _schema(engine) == first


def test_a_new_database_has_no_priority(tmp_path: Path):
    engine = create_engine(f"sqlite:///{tmp_path / 'new.db'}")
    SQLModel.metadata.create_all(engine)
    _migrate_sqlite_schema(engine)
    schema = _schema(engine)
    assert "priority" not in schema["molecules"] | schema["entrypoints"]
    assert schema["queue"] == ["time_started", "time_created"]
