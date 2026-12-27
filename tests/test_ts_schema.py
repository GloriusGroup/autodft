"""TS schema: ts_reactions, molecules.kind, ts_* task types."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import text
from sqlmodel import Session, SQLModel, create_engine, select

import autodft.models  # noqa: F401 - registers every table
from autodft.api import admin_ops
from autodft.config import Settings
from autodft.db import _migrate_sqlite_schema, get_engine, init_db, reset_engine
from autodft.models import Molecule, TaskType, TsReaction
from autodft.models.molecule import species

OLD_TYPES = [
    "confsearch", "optimization", "singlepoint", "singlepoint_vert_ox", "singlepoint_vert_red",
    "singlepoint_vert_spin_change", "singlepoint_nbo", "singlepoint_uvvis", "singlepoint_nmr",
    "singlepoint_soc", "esd_isc", "esd_risc", "esd_ic", "esd_fluor", "esd_isc_t1s0", "esd_phosp",
]
TS_TYPES = ["ts_endpoints", "ts_neb", "ts_opt", "ts_irc", "ts_confsearch", "ts_singlepoint"]


def test_the_ts_types_are_appended_and_nothing_else_changed():
    assert [t.value for t in TaskType] == OLD_TYPES + TS_TYPES


def test_a_reaction_round_trips(session):
    host = Molecule(smiles="C>>C", project_name="p", kind="ts")
    session.add(host)
    session.commit()
    host_id = host.id
    row = TsReaction(
        project_name="p", host_molecule_id=host_id, reactant_state_ids="[1, 1]",
        product_state_ids="[2]", charge=-1, multiplicity=2, spin_sets_json="[1]",
        mapping_json="{}", active_bonds_json="[]", orca_version="7.0", neb_level="gfn2",
        stage="neb", status="running", flag="connects other species", error="e",
        options_json="{}", results_json="{}",
    )
    session.add(row)
    session.commit()
    session.expunge_all()
    got = session.exec(select(TsReaction)).one()
    assert (got.project_name, got.host_molecule_id, got.reactant_state_ids, got.product_state_ids) == (
        "p", host_id, "[1, 1]", "[2]")
    assert (got.charge, got.multiplicity, got.spin_sets_json, got.mapping_json) == (-1, 2, "[1]", "{}")
    assert (got.active_bonds_json, got.orca_version, got.neb_level) == ("[]", "7.0", "gfn2")
    assert (got.stage, got.status, got.flag, got.error) == ("neb", "running", "connects other species", "e")
    assert (got.options_json, got.results_json) == ("{}", "{}")
    assert got.created_at and got.updated_at


def test_defaults_and_the_species_filter(session):
    session.add(Molecule(smiles="C", project_name="p"))
    session.add(Molecule(smiles="C>>C", project_name="p", kind="ts"))
    session.commit()
    assert Molecule().kind is None
    assert [m.smiles for m in session.exec(select(Molecule).where(species())).all()] == ["C"]


def test_an_existing_database_gets_the_kind_column(tmp_path: Path):
    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    SQLModel.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text("DROP INDEX IF EXISTS ix_ts_reactions_project_name"))
        conn.execute(text("ALTER TABLE molecules DROP COLUMN kind"))
        conn.execute(text("INSERT INTO molecules (smiles, project_name, priority, archived, created_at)"
                          " VALUES ('C', 'p', 10, 0, '2026-01-01')"))
    for _ in range(2):
        _migrate_sqlite_schema(engine)
    with engine.connect() as conn:
        columns = {row[1] for row in conn.execute(text("PRAGMA table_info(molecules)"))}
        kinds = conn.execute(text("SELECT kind FROM molecules")).all()
        indexes = {row[1] for row in conn.execute(text("PRAGMA index_list(ts_reactions)"))}
    assert "kind" in columns
    assert kinds == [(None,)]
    assert "ix_ts_reactions_project_name" in indexes


def test_init_db_creates_the_table(tmp_path: Path):
    settings = Settings()
    settings.storage.data_path = str(tmp_path)
    reset_engine()
    try:
        init_db(settings)
        with get_engine(settings).connect() as conn:
            tables = {row[0] for row in conn.execute(text("SELECT name FROM sqlite_master WHERE type='table'"))}
    finally:
        reset_engine()
    assert "ts_reactions" in tables


def test_the_reset_counts_and_empties_reactions(session, tmp_path):
    host = Molecule(smiles="C>>C", project_name="p", kind="ts")
    session.add(host)
    session.commit()
    session.add(TsReaction(project_name="p", host_molecule_id=host.id, reactant_state_ids="[1]",
                           product_state_ids="[2]", orca_version="7.0"))
    session.commit()
    assert admin_ops.preview_database_reset(session)["rows"]["ts_reactions"] == 1
    comp, exp = tmp_path / "comp", tmp_path / "exp"
    comp.mkdir()
    exp.mkdir()
    result = admin_ops.reset_database(session, comp, exp, data_path=tmp_path / "data",
                                      scheduler=None, background=False)
    assert result["rows"]["ts_reactions"] == 1
    assert session.exec(select(TsReaction)).all() == []
