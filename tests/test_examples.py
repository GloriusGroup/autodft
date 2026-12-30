"""The examples that open the database: the CLI's host check, and an archive refused while work is in flight."""

from __future__ import annotations

import importlib.util
import json
import socket
import sys
from pathlib import Path

import pytest

from autodft.db import get_session
from autodft.models import ComputationTask, TaskStatus
from autodft.refusals import Refused
from tests.test_export_tree import PROJECT, _standard, db  # noqa: F401 - db is a fixture

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _load(name: str):
    sys.path.insert(0, str(EXAMPLES))
    try:
        spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(EXAMPLES))


@pytest.fixture()
def config(db, tmp_path) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(f'[storage]\ndata_path = "{db.data_path}"\n')
    return path


@pytest.mark.parametrize("name", ["01_submit_via_python", "03_monitor_progress", "04_export_results"])
def test_importing_an_example_opens_nothing(name):
    _load(name)


def test_another_hosts_lock_refuses_the_database(db, config):
    database = _load("_database")
    (db.data_path / "controller.lock").write_text(json.dumps({"host": "elsewhere.invalid", "pid": 1}))
    with pytest.raises(SystemExit, match="elsewhere.invalid"):
        database.open_database(config)
    (db.data_path / "controller.lock").write_text(json.dumps({"host": socket.gethostname(), "pid": 1}))
    assert database.open_database(config).data_path == db.data_path


def test_the_database_needs_an_explicit_config(db, config, monkeypatch):
    database = _load("_database")
    monkeypatch.delenv("AUTODFT_CONFIG", raising=False)
    with pytest.raises(SystemExit, match="AUTODFT_CONFIG"):
        database.open_database()
    monkeypatch.setenv("AUTODFT_CONFIG", str(config))
    assert database.open_database().data_path == db.data_path


def test_the_rest_exports_wait_for_each_other(monkeypatch):
    module = _load("05_export_via_rest_api")
    calls, polls = [], iter([{"id": 1, "status": "running"}, {"id": 1, "status": "succeeded"}])

    def call(method, path, body=None, params=None):
        calls.append((method, path))
        return next(polls) if method == "GET" else {"project": "nho/p", "job": {"id": 1, "status": "running"}}

    monkeypatch.setattr(module, "call", call)
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    assert module.wait_for(module.export_project("p", "nho"))["status"] == "succeeded"
    assert calls == [("POST", "/api/projects/nho:p/export"), ("GET", "/api/jobs/1"), ("GET", "/api/jobs/1")]


@pytest.fixture()
def export(db, monkeypatch):
    module = _load("04_export_results")
    monkeypatch.setattr(module, "settings", lambda: db)
    user, project = PROJECT.split("/")
    monkeypatch.setattr(module, "USER", user)
    return lambda: module.archive(project, user)


def test_the_archive_refuses_while_a_controller_holds_the_lock(db, export):
    _standard(db)
    (db.data_path / "controller.lock").write_text(json.dumps({"host": socket.gethostname(), "pid": 1}))
    with pytest.raises(Refused, match="stop the controller"):
        export()


def test_the_archive_refuses_while_a_task_is_in_flight(db, export):
    _standard(db)
    with get_session() as session:
        task = session.get(ComputationTask, 1)
        task.status = TaskStatus.pending
        session.add(task)
        session.commit()
    with pytest.raises(Refused, match="in flight"):
        export()
    assert any((db.comp_data_path).iterdir())


def test_the_archive_runs_once_all_is_settled(db, export):
    mol_id, _, _ = _standard(db)
    assert export()["result"]["archived"] == 1
    assert not (db.comp_data_path / f"mol_{mol_id}").exists()


def test_the_db_snapshot_and_progress_read_through_the_service(db, monkeypatch):
    _standard(db)
    user, project = PROJECT.split("/")
    monitor, export = _load("03_monitor_progress"), _load("04_export_results")
    monkeypatch.setattr(monitor, "open_database", lambda: db)
    monkeypatch.setattr(export, "settings", lambda: db)
    snap = monitor.snapshot_via_db(project, user)
    assert set(snap) == {"overview", "cluster", "failed_entrypoints", "project"}
    assert snap["overview"]["molecules"] == 1 and snap["project"]["name"] == PROJECT
    assert export.project_progress(project, user) == {key: snap["project"][key]
                                                      for key in ("submission_progress", "success_rate")}


def test_the_submit_example_records_advanced_and_the_tolerance(db, monkeypatch):
    from autodft.models import CalculationEntrypoint

    example = _load("01_submit_via_python")
    monkeypatch.setattr(example, "settings", lambda: db)
    out = example.submit("CCO", "q", imag_freq_tolerance=-10.0)
    with get_session() as session:
        meta = json.loads(session.get(CalculationEntrypoint, out["queued"][0]["queue_id"]).request_metadata)
    assert meta["project_name"] == "admin/q" and meta["imag_freq_tolerance"] == -10.0 and meta["advanced"]
