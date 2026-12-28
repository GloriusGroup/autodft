"""The status commands and the --project form of the admin commands."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from typer.testing import CliRunner

from autodft.cli.main import app
from autodft.config import Settings
from autodft.db import get_session, reset_engine
from autodft.models import (
    CalculationEntrypoint, ComputationHeader, ComputationJob, ComputationTask, Molecule, MoleculeState, TaskStatus,
    TaskType,
)
from tests.conftest import init_test_db

runner = CliRunner()


@pytest.fixture()
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTODFT_DATA_PATH", str(tmp_path))
    settings = Settings()
    settings.storage.data_path = str(tmp_path)
    reset_engine()
    init_test_db(settings)
    yield
    reset_engine()


def _task(session, smiles="c1cc[nH]c1", project="nho/p") -> ComputationTask:
    mol = Molecule(smiles=smiles, project_name=project)
    session.add(mol)
    session.flush()
    state = MoleculeState(molecule_id=mol.id, description="S0", multiplicity=1, charge=0)
    session.add(state)
    session.flush()
    header = ComputationHeader(header_text="! B3LYP def2-SVP")
    session.add(header)
    session.flush()
    task = ComputationTask(state_id=state.id, header_id=header.id, task_type=TaskType.optimization,
                           status=TaskStatus.failed)
    session.add(task)
    session.flush()
    return task


def _invoke(empty_config, *args):
    return runner.invoke(app, [*args, "--config", str(empty_config)])


@pytest.mark.parametrize("slurm_status", [None, "COMPLETING", "OUT_OF_MEMORY", "NODE_FAIL", "SUBMITTING"])
def test_status_jobs_shows_an_unstyled_slurm_state(db, empty_config, slurm_status):
    with get_session() as session:
        task = _task(session)
        session.add(ComputationJob(task_id=task.id, attempt=1, slurm_status=slurm_status, fail_reason="[bad] input"))
        session.commit()
    result = _invoke(empty_config, "status", "jobs")
    assert result.exit_code == 0, result.output
    assert (slurm_status or "-") in result.output
    assert "[bad] input" in result.output


def test_status_shows_bracketed_smiles_verbatim(db, empty_config):
    with get_session() as session:
        _task(session)
        session.commit()
    for args in (("status", "molecules"), ("status", "molecule", "1")):
        result = _invoke(empty_config, *args)
        assert result.exit_code == 0, result.output
        assert "c1cc[nH]c1" in result.output


def test_status_queue_lists_only_waiting_entrypoints_most_urgent_first(db, empty_config):
    now = datetime.now(timezone.utc)
    with get_session() as session:
        session.add(CalculationEntrypoint(smiles="CCO", request_metadata="{}", priority=50, time_started=now))
        session.add(CalculationEntrypoint(smiles="CCN", request_metadata="{}", priority=1,
                                          time_created=now - timedelta(minutes=2)))
        session.add(CalculationEntrypoint(smiles="CCC", request_metadata="{}", priority=99,
                                          time_created=now - timedelta(minutes=1)))
        session.commit()
    result = _invoke(empty_config, "status", "queue")
    assert result.exit_code == 0, result.output
    assert "CCO" not in result.output
    assert result.output.index("CCC") < result.output.index("CCN")


def test_status_overview_counts_the_dashboards_running_and_pending_groups(db, empty_config):
    with get_session() as session:
        task = _task(session)
        for status in ("RUNNING", "COMPLETING", "PENDING", "CONFIGURING", "SUBMITTING"):
            session.add(ComputationJob(task_id=task.id, attempt=1, slurm_status=status))
        session.commit()
    result = _invoke(empty_config, "status", "overview")
    assert result.exit_code == 0, result.output
    lines = {line.split("│")[1].strip(): line.split("│")[2].strip()
             for line in result.output.splitlines() if line.count("│") == 3}
    assert lines["Running jobs"] == "2"
    assert lines["Pending jobs"] == "3"


@pytest.mark.parametrize("args", [
    ("admin", "requeue-failed"), ("admin", "backfill-results"), ("admin", "progress"), ("status", "molecules"),
    ("admin", "export"), ("admin", "export-files"),
])
def test_a_bare_project_name_that_matches_nothing_is_refused(db, empty_config, args):
    with get_session() as session:
        _task(session, project="nho/phenols")
        session.commit()
    result = _invoke(empty_config, *args, "--project", "phenols")
    assert result.exit_code == 1, result.output
    assert "owner/project" in result.output
    assert _invoke(empty_config, "admin", "requeue-failed", "--project", "nho/phenols").exit_code == 0


def test_export_checks_the_format_before_creating_the_folder(db, empty_config, tmp_path):
    with get_session() as session:
        _task(session, project="nho/p")
        session.commit()
    result = _invoke(empty_config, "admin", "export", "--project", "nho/p", "--format", "xml")
    assert result.exit_code == 1
    assert "Unknown format" in result.output
    assert not (tmp_path / "export_data" / "nho" / "p").exists()
