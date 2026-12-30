"""A COMPLETED job whose output.out is not (yet) complete on the controller's NFS view is re-read, not failed."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import pytest

from autodft.engine import state_machine
from autodft.engine.state_machine import OUTPUT_GRACE_SECONDS, process_finished_jobs
from autodft.models import ComputationJob, SlurmStatus
from autodft.qm.base import QMResult
from autodft.qm.orca.parser import OrcaParser

HEAD = "                         Program Version 7.0.0  -  RELEASE   -\n"
DONE = HEAD + "FINAL SINGLE POINT ENERGY      -114.0\n                             ****ORCA TERMINATED NORMALLY****\n"


class _Engine:
    """Judges by the normal-termination banner only."""

    def check_output(self, job_path, task_type, imag_freq_tolerance=None):
        path = job_path / "output.out"
        text = path.read_text() if path.exists() else ""
        if "TERMINATED NORMALLY" in text:
            return QMResult(success=True, checks={"Termination": True}, orca_version="7.0.0")
        return QMResult(success=False, checks={"Termination": False},
                        orca_version="7.0.0" if "Program Version" in text else None)


@pytest.fixture()
def finished(session, sample_task, tmp_path):
    (tmp_path / "input.xyz").write_text("2\n\nC 0 0 0\nO 1.2 0 0\n")

    def make(status=SlurmStatus.COMPLETED, ended=0.0):
        job = ComputationJob(task_id=sample_task.id, attempt=1, slurm_jobid=1, slurm_status=status,
                             job_path=str(tmp_path),
                             time_end=datetime.now(timezone.utc) - timedelta(seconds=ended))
        session.add(job)
        session.commit()
        return job
    return make


@pytest.mark.parametrize("partial", [None, "", HEAD])
def test_a_truncated_then_complete_output_is_judged_once_complete(session, finished, tmp_path, partial):
    if partial is not None:
        (tmp_path / "output.out").write_text(partial)
    job = finished()
    process_finished_jobs(session, _Engine())
    session.refresh(job)
    assert job.success is None and job.fail_reason is None
    (tmp_path / "output.out").write_text(DONE)
    process_finished_jobs(session, _Engine())
    session.refresh(job)
    assert (job.success, job.orca_version) == (True, "7.0.0")


def test_after_the_grace_period_a_truncated_output_fails(session, finished, tmp_path):
    (tmp_path / "output.out").write_text(HEAD)
    job = finished(ended=OUTPUT_GRACE_SECONDS + 1)
    process_finished_jobs(session, _Engine())
    session.refresh(job)
    assert job.success is False and "Termination" in job.fail_reason


def test_a_failed_slurm_job_is_judged_at_once(session, finished, tmp_path):
    (tmp_path / "output.out").write_text(HEAD)
    job = finished(status=SlurmStatus.FAILED)
    process_finished_jobs(session, _Engine())
    session.refresh(job)
    assert job.success is False


def test_other_failures_of_a_completed_job_are_not_deferred(session, finished, tmp_path):
    class _Unconverged(_Engine):
        def check_output(self, job_path, task_type, imag_freq_tolerance=None):
            return QMResult(success=False, checks={"Termination": True, "SCF Convergence": False})

    job = finished()
    process_finished_jobs(session, _Unconverged())
    session.refresh(job)
    assert job.success is False and "SCF Convergence" in job.fail_reason


def test_the_parser_lists_the_job_folder_before_reading_its_output(tmp_path, monkeypatch):
    listed = []
    real = os.listdir
    monkeypatch.setattr(os, "listdir", lambda path=".": listed.append(str(path)) or real(path))
    (tmp_path / "output.out").write_text(DONE)
    assert OrcaParser._load_output(tmp_path) == DONE
    assert listed == [str(tmp_path)]


def test_the_grace_period_spans_the_nfs_directory_cache():
    # acdirmax: 60 s by default; the stale view was seen for ~12 s on the cluster.
    assert OUTPUT_GRACE_SECONDS >= 60
    assert state_machine.OUTPUT_GRACE_SECONDS == OUTPUT_GRACE_SECONDS


def test_an_orca_error_termination_is_final(session, finished, tmp_path):
    (tmp_path / "output.out").write_text(HEAD + "ORCA finished by error termination in LEANSCF\n  .... aborting the run\n")
    job = finished()
    process_finished_jobs(session, _Engine())
    session.refresh(job)
    assert job.success is False
