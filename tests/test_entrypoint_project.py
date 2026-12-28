"""The entrypoint's project in SQL: calculation_entrypoints' expression index, entry_project_column and in_project."""

from __future__ import annotations

import pytest
from sqlalchemy import text
from sqlmodel import Session, SQLModel, create_engine, select

import autodft.models  # noqa: F401 - registers every table
from autodft import accounts, service
from autodft.api.admin_ops import _queued_entrypoint_ids
from autodft.api.identity import local_admin
from autodft.api.submission import SubmissionRefused, SubmitRequest, new_entrypoint
from autodft.db import _migrate_sqlite_schema, get_session
from autodft.models import CalculationEntrypoint
from autodft.models.entrypoint import entry_project_column

INDEX = "ix_calculation_entrypoints_project"
# (metadata, started, processing_error); NaN/Infinity is JSON to Python, not to SQLite's json_valid.
ROWS = [
    ('{"project_name": "admin/p"}', None, None),
    ('{"project_name": "admin/q"}', None, None),
    ('{"project_name": "admin/p", "x": 1}', "2026-01-02", None),
    ('{"project_name": "admin/p", "x": Infinity}', None, None),
    ('{"project_name": "admin/p", "x": NaN}', "2026-01-02", "bad"),
    ('{"project_name": "admin/p", "x": -Infinity}', None, "bad"),
    ("not json", None, None), ('{"project_name": "admin/p"', None, None), ("[1]", None, None),
    ('{"project_name": 5}', None, None), ("{}", None, None), ("", None, None),
]
NAMES = ("admin/p", "admin/q", "admin/none")


def _fill(conn) -> None:
    for metadata, started, error in ROWS:
        conn.execute(text("INSERT INTO calculation_entrypoints (smiles, request_metadata, priority, time_created, "
                          "time_started, processing_error) VALUES ('C', :m, 10, '2026-01-01', :s, :e)"),
                     {"m": metadata, "s": started, "e": error})


def _database(tmp_path):
    """Tables without the index, holding entrypoints with every kind of metadata."""
    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    SQLModel.metadata.create_all(engine)
    with engine.begin() as conn:
        _fill(conn)
    return engine


def _indexes(engine) -> set[str]:
    with engine.connect() as conn:
        return {row[1] for row in conn.execute(text("PRAGMA index_list(calculation_entrypoints)"))}


def _plan(session, statement) -> str:
    sql = str(statement.compile(session.get_bind(), compile_kwargs={"literal_binds": True}))
    return " ".join(str(row) for row in session.connection().execute(text(f"EXPLAIN QUERY PLAN {sql}")))


def _python(session, name) -> list[int]:
    """The ids the pre-index code matched: every row parsed in Python."""
    return sorted(e.id for e in session.exec(select(CalculationEntrypoint)).all() if accounts.entry_project(e) == name)


def test_an_existing_database_gets_the_index(tmp_path):
    engine = _database(tmp_path)
    assert INDEX not in _indexes(engine)
    _migrate_sqlite_schema(engine)
    _migrate_sqlite_schema(engine)  # idempotent
    assert INDEX in _indexes(engine)


def test_the_project_queries_use_the_index(tmp_path):
    engine = _database(tmp_path)
    _migrate_sqlite_schema(engine)
    with Session(engine) as session:
        assert INDEX in _plan(session, select(CalculationEntrypoint.id).where(entry_project_column() == "admin/p"))
        # in_project's scan of the rows SQLite reads no project from.
        assert INDEX in _plan(session, select(CalculationEntrypoint.id).where(entry_project_column().is_(None)))


def test_in_project_matches_what_python_matched(tmp_path):
    engine = _database(tmp_path)
    _migrate_sqlite_schema(engine)
    with Session(engine) as session:
        for name in NAMES:
            found = session.exec(select(CalculationEntrypoint.id).where(accounts.in_project(session, name))).all()
            assert sorted(found) == _python(session, name)
            assert sorted(_queued_entrypoint_ids(session, name)) == _python(session, name)
        # Two of admin/p's five rows are NaN/Infinity: SQL alone misses them.
        assert len(_python(session, "admin/p")) == 5
        assert len(session.exec(select(CalculationEntrypoint.id).where(entry_project_column() == "admin/p")).all()) == 2


def test_the_project_detail_and_lists_count_every_row(db):
    with get_session() as session:
        _fill(session.connection())
        session.commit()
        caller = local_admin()
        queued = {e["id"] for e in service._queue(session, caller, "admin/p", None, None, None, 0)[0]}
        failed = {e["id"] for e in service._failed_submissions(session, caller, "admin/p", None, None, None, 0)[0]}
        rows = session.exec(select(CalculationEntrypoint)).all()
    mine = [e for e in rows if accounts.entry_project(e) == "admin/p"]
    assert queued == {e.id for e in mine if e.time_started is None} and len(queued) == 3
    assert failed == {e.id for e in mine if e.processing_error} and len(failed) == 2
    assert service._project("admin/p")["submission_progress"] == {"total": 5, "started": 2}


@pytest.mark.parametrize("option", ["conformer_diversity_window", "esd_temperature_k", "esd_tn_window_ev"])
def test_a_non_finite_option_is_refused(option):
    body = SubmitRequest(smiles="C", request_esd=True, **{option: float("inf")})
    with pytest.raises(SubmissionRefused, match="finite"):
        new_entrypoint(body, "C", "admin/p", "admin", (None, None, None))


def test_a_non_finite_number_never_reaches_the_queue():
    advanced = {"optimization": {"x": float("nan")}}  # free-form, so past the model's check
    with pytest.raises(SubmissionRefused, match="finite"):
        new_entrypoint(SubmitRequest(smiles="C"), "C", "admin/p", "admin", (None, None, None), advanced)


def test_the_api_refuses_infinity_on_every_submit_route(tmp_path):
    from tests.conftest import api_client

    body = '{"smiles": "CCO", "project": "p", "conformer_diversity_window": 1e999}'
    batch = '{"smiles_list": ["CCO"], "project": "p", "conformer_diversity_window": 1e999}'
    with api_client(tmp_path) as (client, auth, _):
        for route, payload in (("/api/submit", body), ("/api/submit-batch", batch)):
            res = client.post(route, content=payload, headers={**auth, "Content-Type": "application/json"})
            assert res.status_code == 400 and "finite" in res.json()["detail"], route
        with get_session() as session:
            assert session.exec(select(CalculationEntrypoint)).all() == []
