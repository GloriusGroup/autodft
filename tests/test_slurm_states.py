"""sacct parsing and the polling of jobs in long or unrecognised SLURM states."""

from __future__ import annotations

import logging
import subprocess

import pytest
from sqlmodel import select

from autodft.config import Settings
from autodft.engine import scheduler as scheduler_mod
from autodft.engine.scheduler import NOT_IN_SLURM, SlurmScheduler
from autodft.engine.state_machine import (
    create_retry_jobs,
    process_finished_jobs,
    update_running_jobs,
    update_task_statuses,
)
from autodft.models import ComputationJob, SlurmStatus, TaskStatus
from autodft.qm.base import QMResult


def _fake_sacct(
    states: dict[str, str | list[tuple[str, str]]], steps: int = 3, queue: dict[str, tuple[str, str]] | None = None,
    sacct_fails: bool = False, squeue_fails: bool = False, scancel_fails: bool = False,
):
    """A subprocess.run stand-in that formats like sacct for the flags it is given.

    *queue* is what slurmctld holds, ``{job_id: (state, reason)}``, for squeue.
    A *states* value may be several ``(state, submit)`` records under one reused id.
    """
    calls: list[list[str]] = []
    queue = queue or {}

    def run(cmd, **kwargs):
        argv = " ".join(cmd).split()  # also covers the `bash -l -c "..."` fallback
        calls.append(argv)
        if argv[0] == "scancel":
            if scancel_fails:
                raise subprocess.CalledProcessError(1, cmd, output="", stderr="scancel: error")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        ids = argv[argv.index("-j") + 1].split(",")
        if argv[0] == "squeue":
            if squeue_fails:
                raise subprocess.CalledProcessError(1, cmd, output="", stderr="Unable to contact slurm controller")
            rows = [(j, *queue[j]) for j in ids if j in queue]
            if not rows and len(ids) == 1:
                # Real squeue: a lone id it does not hold is an error, several give empty output.
                raise subprocess.CalledProcessError(
                    1, cmd, output="", stderr="slurm_load_jobs error: Invalid job id specified",
                )
            out = "".join(f"{j}|{s}|{r}\n" for j, s, r in rows)
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
        if sacct_fails:
            raise subprocess.CalledProcessError(1, cmd, output="", stderr="slurmdbd: error")
        since = argv[argv.index("-S") + 1] if "-S" in argv else ""
        rows = []
        for jid in ids:
            records = states.get(jid, [])
            if isinstance(records, str):
                records = [(records, "2026-12-27T12:00:00")]
            for state, submit in records:
                if submit < since and state not in ("PENDING", "RUNNING"):
                    continue  # -S: finished before the window
                rows.append((jid, state, submit))
                if "-X" not in argv:
                    rows += [(f"{jid}.batch", "COMPLETED", submit)]
                    rows += [(f"{jid}.{i}", "COMPLETED", submit) for i in range(steps)]
        with_submit = any(a.startswith("--format=") and "Submit" in a for a in argv)
        if "-P" in argv:
            out = "".join(f"{j}|{s}|{t}\n" if with_submit else f"{j}|{s}\n" for j, s, t in rows)
        else:
            # Fixed-width columns: State is 10 wide and a longer value ends in "+".
            out = "".join(f"{j:>12} {s if len(s) <= 10 else s[:9] + '+':>10} \n" for j, s, _ in rows)
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    run.calls = calls
    return run


@pytest.fixture()
def fake_sacct(monkeypatch):
    def install(states, **kwargs):
        fake = _fake_sacct(states, **kwargs)
        monkeypatch.setattr(scheduler_mod.subprocess, "run", fake)
        return fake
    return install


class TestSacctParsing:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("OUT_OF_MEMORY", "OUT_OF_MEMORY"),
            ("CANCELLED by 123", "CANCELLED"),
            ("REQUEUE_HOLD", "REQUEUE_HOLD"),
            ("SPECIAL_EXIT", "SPECIAL_EXIT"),
            ("SOME_NEW_STATE", "SOME_NEW_STATE"),
        ],
    )
    def test_single_query_keeps_the_whole_state(self, fake_sacct, raw, expected):
        fake_sacct({"123": raw})
        assert SlurmScheduler().get_status("123") == expected

    def test_batched_query_reads_every_line(self, fake_sacct):
        fake_sacct({
            "101": "OUT_OF_MEMORY", "102": "CANCELLED by 123", "103": "REQUEUE_HOLD",
            "104": "SOME_NEW_STATE", "105": "RUNNING",
        }, queue={"106": ("PENDING", "None")})
        assert SlurmScheduler().get_statuses(["101", "102", "103", "104", "105", "106"]) == {
            "101": "OUT_OF_MEMORY", "102": "CANCELLED", "103": "REQUEUE_HOLD",
            "104": "SOME_NEW_STATE", "105": "RUNNING", "106": "PENDING",
        }

    def test_a_job_neither_sacct_nor_squeue_knows_on_two_polls_is_not_in_slurm(self, fake_sacct):
        fake_sacct({"101": "RUNNING"})
        scheduler = SlurmScheduler()
        assert scheduler.get_statuses(["101", "106", "107"]) == {"101": "RUNNING", "106": "UNKNOWN", "107": "UNKNOWN"}
        assert scheduler.get_statuses(["101", "106", "107"]) == {
            "101": "RUNNING", "106": NOT_IN_SLURM, "107": NOT_IN_SLURM,
        }

    def test_a_lone_id_squeue_does_not_hold_counts_as_a_miss(self, fake_sacct):
        fake_sacct({})
        scheduler = SlurmScheduler()
        assert scheduler.get_statuses(["106"]) == {"106": "UNKNOWN"}
        assert scheduler.get_statuses(["106"]) == {"106": NOT_IN_SLURM}

    def test_a_miss_between_finds_starts_the_count_again(self, fake_sacct):
        scheduler = SlurmScheduler()
        fake_sacct({})
        assert scheduler.get_statuses(["106"]) == {"106": "UNKNOWN"}
        fake_sacct({}, queue={"106": ("PENDING", "None")})
        assert scheduler.get_statuses(["106"]) == {"106": "PENDING"}
        fake_sacct({})
        assert scheduler.get_statuses(["106"]) == {"106": "UNKNOWN"}

    def test_a_failed_query_leaves_the_job_unknown(self, fake_sacct):
        fake_sacct({}, squeue_fails=True)
        assert SlurmScheduler().get_statuses(["106"]) == {"106": "UNKNOWN"}
        fake = fake_sacct({}, sacct_fails=True)
        assert SlurmScheduler().get_statuses(["106"]) == {"106": "UNKNOWN"}
        assert all(c[0] == "sacct" for c in fake.calls)  # squeue alone cannot tell a finished job from none

    def test_an_old_job_under_a_reused_id_is_not_read_for_a_new_one(self, fake_sacct):
        fake_sacct({"636430": [("COMPLETED", "2025-04-29T08:08:39")]}, queue={"636430": ("PENDING", "None")})
        assert SlurmScheduler().get_statuses(["636430"]) == {"636430": "PENDING"}

    def test_the_latest_submission_under_a_reused_id_wins(self, fake_sacct):
        fake_sacct({"636430": [("COMPLETED", "2025-04-29T08:08:39"), ("PENDING", "2026-12-27T15:43:02")]})
        assert SlurmScheduler().get_statuses(["636430"]) == {"636430": "PENDING"}

    def test_queries_ask_for_allocations_only_in_parsable_form(self, fake_sacct):
        fake = fake_sacct({"101": "RUNNING"})
        SlurmScheduler().get_status("101")
        SlurmScheduler().get_statuses(["101"])
        for argv in fake.calls:
            assert "-X" in argv and "-P" in argv


@pytest.fixture()
def submitted_job(session, sample_task, tmp_path):
    job = ComputationJob(
        task_id=sample_task.id, attempt=1, slurm_jobid=123,
        slurm_status=SlurmStatus.RUNNING, job_path=str(tmp_path),
    )
    session.add(job)
    session.commit()
    session.refresh(job)
    return job


_FAILED_RUN = QMResult(success=False, checks={"Termination": False})


class _Engine:
    def check_output(self, job_path, task_type, imag_freq_tolerance=None):
        return _FAILED_RUN


class TestPolling:
    def test_an_oom_kill_reaches_the_memory_escalation(self, session, submitted_job, fake_sacct):
        fake_sacct({"123": "OUT_OF_MEMORY"})
        update_running_jobs(session, SlurmScheduler())
        process_finished_jobs(session, _Engine())
        session.refresh(submitted_job)
        assert submitted_job.slurm_status == "OUT_OF_MEMORY"
        assert submitted_job.success is False
        assert "OUT_OF_MEMORY" in submitted_job.fail_reason

    def test_a_job_stuck_with_a_truncated_state_is_polled_and_judged(
        self, session, submitted_job, fake_sacct,
    ):
        submitted_job.slurm_status = "OUT_OF_ME"
        session.add(submitted_job)
        session.commit()

        fake_sacct({"123": "OUT_OF_MEMORY"})
        update_running_jobs(session, SlurmScheduler())
        process_finished_jobs(session, _Engine())
        session.refresh(submitted_job)
        assert submitted_job.success is False
        assert "OUT_OF_MEMORY" in submitted_job.fail_reason
        assert submitted_job.time_end is not None

    def test_an_unrecognised_state_fails_the_job_and_is_logged_once(
        self, session, submitted_job, fake_sacct, caplog,
    ):
        fake = fake_sacct({"123": "SOME_NEW_STATE"})
        with caplog.at_level(logging.WARNING, logger="autodft.engine.state_machine"):
            update_running_jobs(session, SlurmScheduler())
            update_running_jobs(session, SlurmScheduler())
        session.refresh(submitted_job)
        assert submitted_job.slurm_status == "SOME_NEW_STATE"
        assert submitted_job.success is False
        assert "SOME_NEW_STATE" in submitted_job.fail_reason
        assert submitted_job.time_end is not None
        assert sum("SOME_NEW_STATE" in r.getMessage() for r in caplog.records) == 1
        assert len(fake.calls) == 1  # a judged job is not polled again

    def test_a_job_with_an_id_and_no_status_is_polled_and_judged(self, session, submitted_job, fake_sacct):
        submitted_job.slurm_status = None
        session.add(submitted_job)
        session.commit()

        fake = fake_sacct({"123": "SOME_NEW_STATE"})
        update_running_jobs(session, SlurmScheduler())
        session.refresh(submitted_job)
        assert fake.calls and fake.calls[0][0] == "sacct"
        assert submitted_job.slurm_status == "SOME_NEW_STATE"
        assert submitted_job.success is False
        assert "SOME_NEW_STATE" in submitted_job.fail_reason

    def test_a_requeue_hold_keeps_being_polled(self, session, submitted_job, fake_sacct):
        fake_sacct({"123": "REQUEUE_HOLD"})
        update_running_jobs(session, SlurmScheduler())
        session.refresh(submitted_job)
        assert submitted_job.slurm_status == "REQUEUE_HOLD"
        assert submitted_job.success is None

        fake_sacct({"123": "COMPLETED"})
        update_running_jobs(session, SlurmScheduler())
        session.refresh(submitted_job)
        assert submitted_job.slurm_status == "COMPLETED"

    def test_a_job_slurm_has_no_record_of_fails_on_the_second_miss(self, session, submitted_job, fake_sacct):
        fake_sacct({})
        scheduler = SlurmScheduler()
        update_running_jobs(session, scheduler)
        session.refresh(submitted_job)
        assert submitted_job.slurm_status == "UNKNOWN"
        assert submitted_job.success is None

        update_running_jobs(session, scheduler)
        session.refresh(submitted_job)
        assert submitted_job.slurm_status == NOT_IN_SLURM
        assert submitted_job.success is False
        assert submitted_job.fail_reason == "SLURM has no record of the job"
        assert submitted_job.time_end is not None

    def test_an_unknown_job_stays_in_flight_while_slurm_cannot_be_asked(
        self, session, submitted_job, fake_sacct,
    ):
        fake_sacct({}, squeue_fails=True)
        update_running_jobs(session, SlurmScheduler())
        session.refresh(submitted_job)
        assert submitted_job.slurm_status == "UNKNOWN"
        assert submitted_job.success is None


class TestUnsatisfiable:
    @pytest.mark.parametrize("reason", sorted(SlurmScheduler._UNSATISFIABLE_REASONS))
    def test_a_job_that_can_never_run_is_cancelled_and_failed(
        self, session, submitted_job, fake_sacct, reason,
    ):
        fake = fake_sacct({"123": "PENDING"}, queue={"123": ("PENDING", reason)})
        update_running_jobs(session, SlurmScheduler())
        session.refresh(submitted_job)
        assert ["scancel", "123"] in fake.calls
        assert submitted_job.success is False
        assert submitted_job.fail_reason == f"unsatisfiable: {reason}"
        assert submitted_job.slurm_status == "CANCELLED"
        assert submitted_job.time_end is not None

    @pytest.mark.parametrize("reason", [
        "Resources", "Priority", "None", "Dependency", "JobHeldUser", "BeginTime",
        "AssocMaxJobsLimit", "QOSMaxJobsPerUserLimit", "ReqNodeNotAvail, UnavailableNodes:worker.additive_3",
        "PartitionNodeLimit", "InvalidAccount", "InvalidQOS",
    ])
    def test_a_job_that_waits_is_left_alone(self, session, submitted_job, fake_sacct, reason):
        fake = fake_sacct({"123": "PENDING"}, queue={"123": ("PENDING", reason)})
        update_running_jobs(session, SlurmScheduler())
        session.refresh(submitted_job)
        assert not any(c[0] == "scancel" for c in fake.calls)
        assert submitted_job.slurm_status == "PENDING"
        assert submitted_job.success is None

    def test_the_task_fails_at_once_without_a_retry(
        self, session, sample_task, submitted_job, fake_sacct, tmp_path,
    ):
        settings = Settings()
        settings.storage.comp_data_path = str(tmp_path)
        sample_task.status = TaskStatus.pending
        sample_task.task_path = str(tmp_path / "task")
        session.add(sample_task)
        session.commit()

        fake_sacct({"123": "PENDING"}, queue={"123": ("PENDING", "PartitionConfig")})
        update_running_jobs(session, SlurmScheduler())
        update_task_statuses(session, settings.pipeline.max_attempts)
        create_retry_jobs(session, settings, True)
        session.commit()

        jobs = session.exec(select(ComputationJob).where(ComputationJob.task_id == sample_task.id)).all()
        assert [j.fail_reason for j in jobs] == ["unsatisfiable: PartitionConfig"]
        session.refresh(sample_task)
        assert sample_task.status == TaskStatus.failed

    def test_a_failed_scancel_leaves_the_job_for_the_next_tick(self, session, submitted_job, fake_sacct):
        fake_sacct({"123": "PENDING"}, queue={"123": ("PENDING", "PartitionConfig")}, scancel_fails=True)
        update_running_jobs(session, SlurmScheduler())
        session.refresh(submitted_job)
        assert submitted_job.success is None
        assert submitted_job.slurm_status == "PENDING"

    def test_reasons_are_read_only_for_pending_jobs(self, session, submitted_job, fake_sacct):
        fake = fake_sacct({"123": "RUNNING"}, queue={"123": ("RUNNING", "None")})
        update_running_jobs(session, SlurmScheduler())
        assert [c[0] for c in fake.calls] == ["sacct"]


def _pending_jobs(session, task, count):
    jobs = [
        ComputationJob(task_id=task.id, attempt=1, slurm_jobid=500 + i, slurm_status=SlurmStatus.PENDING)
        for i in range(count)
    ]
    session.add_all(jobs)
    session.commit()
    return jobs


class TestUnsatisfiableGuard:
    def _run(self, session, fake_sacct, jobs, reasons, caplog):
        queue = {str(j.slurm_jobid): ("PENDING", reasons.get(j.slurm_jobid, "Priority")) for j in jobs}
        fake = fake_sacct({jid: "PENDING" for jid in queue}, queue=queue)
        with caplog.at_level(logging.WARNING, logger="autodft.engine.state_machine"):
            update_running_jobs(session, SlurmScheduler())
        for job in jobs:
            session.refresh(job)
        return fake

    def test_more_than_ten_with_one_reason_cancel_nothing(self, session, sample_task, fake_sacct, caplog):
        jobs = _pending_jobs(session, sample_task, 30)
        reasons = {j.slurm_jobid: "PartitionConfig" for j in jobs[:11]}
        reasons[jobs[11].slurm_jobid] = "PartitionTimeLimit"
        fake = self._run(session, fake_sacct, jobs, reasons, caplog)
        assert not any(c[0] == "scancel" for c in fake.calls)
        assert all(j.success is None and j.slurm_status == "PENDING" for j in jobs)
        critical = [r for r in caplog.records if r.levelno == logging.CRITICAL]
        assert len(critical) == 1 and "PartitionConfig" in critical[0].getMessage()

    def test_eleven_of_eleven_with_one_reason_cancel_nothing(self, session, sample_task, fake_sacct, caplog):
        jobs = _pending_jobs(session, sample_task, 11)
        fake = self._run(session, fake_sacct, jobs, {j.slurm_jobid: "MaxMemPerLimit" for j in jobs}, caplog)
        assert not any(c[0] == "scancel" for c in fake.calls)
        assert all(j.success is None for j in jobs)
        assert any(r.levelno == logging.CRITICAL for r in caplog.records)

    def test_two_of_two_are_cancelled(self, session, sample_task, fake_sacct, caplog):
        jobs = _pending_jobs(session, sample_task, 2)
        fake = self._run(session, fake_sacct, jobs, {j.slurm_jobid: "MaxMemPerLimit" for j in jobs}, caplog)
        assert sum(c[0] == "scancel" for c in fake.calls) == 2
        assert [j.fail_reason for j in jobs] == ["unsatisfiable: MaxMemPerLimit"] * 2
        assert not any(r.levelno == logging.CRITICAL for r in caplog.records)

    def test_ten_of_ten_are_cancelled(self, session, sample_task, fake_sacct, caplog):
        jobs = _pending_jobs(session, sample_task, 10)
        fake = self._run(session, fake_sacct, jobs, {j.slurm_jobid: "PartitionConfig" for j in jobs}, caplog)
        assert sum(c[0] == "scancel" for c in fake.calls) == 10
        assert [j.success for j in jobs] == [False] * 10
        assert not any(r.levelno == logging.CRITICAL for r in caplog.records)

    def test_ten_of_many_are_still_cancelled(self, session, sample_task, fake_sacct, caplog):
        jobs = _pending_jobs(session, sample_task, 30)
        fake = self._run(session, fake_sacct, jobs, {j.slurm_jobid: "PartitionConfig" for j in jobs[:10]}, caplog)
        assert sum(c[0] == "scancel" for c in fake.calls) == 10
        assert [j.success for j in jobs[:10]] == [False] * 10
        assert not any(r.levelno == logging.CRITICAL for r in caplog.records)


def test_the_login_shell_fallback_quotes_pipe_formats(monkeypatch):
    import shutil

    monkeypatch.setattr(shutil, "which", lambda name: None)
    cmd = SlurmScheduler._command(["printf", "%s", "%i|%T|%r"])
    assert cmd[:3] == ["bash", "-l", "-c"]
    out = subprocess.run(["bash", "-c", cmd[3]], capture_output=True, text=True)
    assert out.stdout == "%i|%T|%r"
