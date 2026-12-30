"""State machine -- all task/job state transitions driven by SQLModel queries.

Every public function accepts a ``Session`` as its first argument so the
caller controls the transaction boundary.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from time import monotonic
from pathlib import Path
from typing import Collection, NamedTuple, Optional

from sqlalchemy import ColumnElement, and_, case, exists, func, or_, update
from sqlmodel import Session, col, select

from autodft import categories
from autodft.config import Settings
from autodft.engine import circuit_breaker, conformer_selection
from autodft.engine.scheduler import NOT_IN_SLURM, Scheduler, SubmitResult
from autodft.extraction import results
from autodft.models.enums import (
    TERMINAL_SLURM_STATES,
    TRANSIENT_SLURM_STATES,
    ProjectJobStatus,
    SlurmStatus,
    TaskStatus,
    TaskType,
)
from autodft.models.geometry import MoleculeGeometry
from autodft.models.header import ComputationHeader
from autodft.models.job import ComputationJob
from autodft.models.molecule import Molecule
from autodft.models.project_job import ProjectJob
from autodft.models.state import MoleculeState, state_metadata
from autodft.models.task import ComputationTask
from autodft.qm.base import QMResult
from autodft.qm.orca import resources, versions
from autodft.qm.orca.parser import (
    ATOM_FREQUENCY, COPY_BACK, DENSITY_CUBES, ELECTRON_COUNT, GXTB_FALLBACK, INPUT_ERROR, MP2_RESPONSE_MEMORY,
    NEB_FLAT, NEB_INTERMEDIATE, TS_MODE_SOFT, OrcaParser, failed_checks, format_checks,
)

logger = logging.getLogger(__name__)


# Steps commit per item and read files before writing: the dashboard thread shares this
# SQLite file, which allows one writer.

# Failed checks that recur identically on every attempt, whatever else failed.
DETERMINISTIC_CHECKS = frozenset({"LibXC Needed", "S1 Stays Bound", GXTB_FALLBACK, NEB_INTERMEDIATE, NEB_FLAT,
                                  INPUT_ERROR})
# Failures that say nothing about the input: a rerun as it was is the retry.
RERUN_AS_IS = frozenset({"Crashed", "Stalled", COPY_BACK})
# Failures an unchanged rerun reproduces: a retry that changes nothing fails the task instead.
NO_UNCHANGED_RERUN = frozenset({TS_MODE_SOFT})

# Consecutive raising job builds after which the task fails.
MAX_BUILD_FAILURES = 10
# On every state of a one-atom molecule, its atomic number: its optimisation runs as a frequency job (ORCA aborts
# an Opt of one atom), and its ox/red spin follows Hund's rule.
SINGLE_ATOM = "single_atom"

# Why an MP2 response retry at its %maxcore cap fails its task instead of rerunning unchanged.
MP2_CAP_REACHED = "MP2 response memory cap reached"

# fail_reason prefix of a job SLURM can never run; its task fails without a retry.
UNSATISFIABLE = "unsatisfiable: "

# One unsatisfiable Reason on more pending jobs than this is a cluster change: nothing is cancelled.
MAX_UNSATISFIABLE_PER_TICK = 10
# A COMPLETED job's output without ORCA's normal termination is re-read this long (s) before it fails:
# the controller's NFS view of a file a node just wrote can lag (directory cache up to acdirmax, 60 s).
OUTPUT_GRACE_SECONDS = 120
# How an ORCA error ends: such an output is final.
_ORCA_ERROR_MARKERS = ("aborting the run", "error termination")

# Consecutive sbatch rejections of a job after which it fails as an attempt.
MAX_SBATCH_REJECTIONS = 3
# fail_reason prefix of an unjudged job whose sbatch failed; SLURM may have accepted it.
SBATCH_FAILED = "sbatch failed"
_SBATCH_RETRYING = f"{SBATCH_FAILED} (retrying)"
# fail_reason prefix of such a job SLURM was found not to have.
_NOT_ACCEPTED = "not in SLURM after"
_SBATCH_REJECTED = re.compile(r"^sbatch failed \(rejected (\d+)/")
# A job written but never handed to sbatch.
UNSENT = (
    col(ComputationJob.slurm_jobid).is_(None),
    col(ComputationJob.slurm_status).is_(None),
    col(ComputationJob.success).is_(None),
)


# ======================================================================
# Step 1 -- Update running jobs from the scheduler
# ======================================================================

def update_running_jobs(session: Session, scheduler: Scheduler) -> None:
    """Refresh every submitted, unfinished job from the scheduler."""

    # Not a transient whitelist: a state in neither set (a new SLURM state,
    # or a width-truncated one from an older parser) would never be polled
    # again nor judged. Unrecognised states are polled until judged below.
    statement = select(ComputationJob).where(
        col(ComputationJob.slurm_jobid).is_not(None),
        or_(
            col(ComputationJob.slurm_status).is_(None),
            col(ComputationJob.slurm_status).in_(sorted(TRANSIENT_SLURM_STATES)),
            and_(
                col(ComputationJob.slurm_status).not_in(sorted(TERMINAL_SLURM_STATES)),
                col(ComputationJob.success).is_(None),
            ),
        ),
    )
    jobs = session.exec(statement).all()

    # One batched query instead of one subprocess per job. See
    # SlurmScheduler.get_statuses -- the per-job loop cost minutes per tick
    # once a few thousand jobs were in flight.
    statuses = scheduler.get_statuses([str(j.slurm_jobid) for j in jobs])

    for job in jobs:
        new_status = statuses.get(str(job.slurm_jobid), SlurmStatus.UNKNOWN)
        logger.debug(
            "Job %d (slurm %s): %s -> %s",
            job.id, job.slurm_jobid, job.slurm_status, new_status,
        )
        job.slurm_status = new_status
        if new_status in TERMINAL_SLURM_STATES:
            job.time_end = datetime.now(timezone.utc)
        elif new_status not in TRANSIENT_SLURM_STATES and job.success is None:
            reason = (
                "SLURM has no record of the job" if new_status == NOT_IN_SLURM
                else f"Unrecognised SLURM state {new_status}"
            )
            logger.warning("Job %d (slurm %s): %s; failing the job", job.id, job.slurm_jobid, reason)
            job.success = False
            job.fail_reason = reason[:500]
            job.time_end = datetime.now(timezone.utc)
        session.add(job)

    pending = [j for j in jobs if j.slurm_status == SlurmStatus.PENDING and j.success is None]
    unsatisfiable = scheduler.get_unsatisfiable([str(j.slurm_jobid) for j in pending]) if pending else {}
    for reason, count in Counter(unsatisfiable.values()).items():
        if count > MAX_UNSATISFIABLE_PER_TICK:
            logger.critical("%d of %d pending jobs turned unsatisfiable (%s) in one tick; "
                            "taken as a cluster-side change, nothing cancelled", count, len(pending), reason)
            unsatisfiable = {}
            break
    for job in pending:
        reason = unsatisfiable.get(str(job.slurm_jobid))
        if reason is None or not scheduler.cancel(str(job.slurm_jobid)):
            continue  # a failed scancel is tried again next tick
        logger.warning("Job %d (slurm %s) can never run (%s); cancelled", job.id, job.slurm_jobid, reason)
        job.slurm_status = SlurmStatus.CANCELLED
        job.success = False
        job.fail_reason = f"{UNSATISFIABLE}{reason}"[:500]
        job.time_end = datetime.now(timezone.utc)
        session.add(job)

    session.flush()


# ======================================================================
# Step 2 -- Process finished jobs (check QM output)
# ======================================================================

def process_finished_jobs(session: Session, qm_engine: OrcaParser, max_attempts: int = 3) -> None:
    """For jobs with a terminal slurm_status but ``success IS NULL``:
    check the QM output, set ``success`` / ``fail_reason``, and extract
    geometries for successful confsearch/optimization jobs. Each job's files
    are read before its first write, and each job commits on its own.
    """

    # Final states only: a job parsed mid-epilog (COMPLETING) fails Termination and escalates.
    statement = select(ComputationJob.id).where(
        col(ComputationJob.slurm_status).in_(sorted(TERMINAL_SLURM_STATES)),
        col(ComputationJob.success).is_(None),
    )
    for job_id in session.exec(statement).all():
        _process_finished_job(session, job_id, qm_engine, max_attempts)
        session.commit()


class _Verdict(NamedTuple):
    success: bool
    fail_reason: Optional[str] = None
    result: Optional[QMResult] = None
    # The optimised XYZ, or why it could not be read.
    xyz: Optional[str] = None
    xyz_error: Optional[Exception] = None
    record: Optional[dict] = None
    # A ts_* job's output files (name -> text, None when missing); see transition_states.OUTPUT_FILES.
    ts_files: Optional[dict] = None


def _process_finished_job(session: Session, job_id: int, qm_engine: OrcaParser, max_attempts: int) -> None:
    """Judge one finished job: read its files with no write pending, then write it under one claim."""
    job = session.get(ComputationJob, job_id)
    if job is None or job.success is not None:
        return
    task = session.get(ComputationTask, job.task_id)
    if task is None:
        logger.error("Job %d references missing task %d", job.id, job.task_id)
        return
    job_path = Path(job.job_path) if job.job_path else None
    verdict = _judge(session, job, task, job_path, qm_engine, max_attempts)
    if verdict is None:
        return

    # Judged or removed since it was read: someone else's write stands.
    if not _claim_finished(session, job_id):
        session.rollback()
        return
    job.success = verdict.success
    if verdict.fail_reason is not None:
        job.fail_reason = verdict.fail_reason
    if verdict.result is not None:
        job.orca_version = verdict.result.orca_version
    job.time_end = job.time_end or datetime.now(timezone.utc)
    session.add(job)

    if not job.success:
        return

    # -- Extract geometries for successful jobs -----------------------

    result = verdict.result
    try:
        if task.task_type == TaskType.confsearch and result.conformers:
            _create_conformer_geometries(
                session, task, result.conformers,
                result.conformer_energies, result.conformer_degeneracies,
            )

        elif task.task_type == TaskType.optimization:
            if verdict.xyz_error is not None:
                raise verdict.xyz_error
            _create_optimization_geometry(session, task, verdict.xyz, result.energy)

        elif task.task_type.value.startswith("ts_"):
            from autodft.engine import transition_states

            if verdict.xyz_error is not None:
                raise verdict.xyz_error
            transition_states.store_outputs(session, task, verdict)
    except Exception as exc:  # noqa: BLE001 - deliberately broad
        logger.exception("Failed to extract geometries for job %d", job.id)
        job.success = False
        job.fail_reason = f"Geometry extraction failed: {type(exc).__name__}: {exc}"[:500]
        session.add(job)
        # Drop anything the failed extraction already wrote. Leaving
        # partial rows behind means the eventual successful retry mixes
        # them into "keep the N lowest conformers", since they carry the
        # same origin_task_id.
        for partial in session.exec(
            select(MoleculeGeometry).where(MoleculeGeometry.origin_task_id == task.id)
        ).all():
            session.delete(partial)

    if job.success and verdict.record is not None:
        # Parsed once here; analyses and exports read it from the database.
        try:
            results.save(session, task, job, verdict.record)
        except Exception:  # noqa: BLE001 - readers re-parse a job without a record
            logger.exception("Could not store the parsed results of job %d", job_id)


def _output_pending(job: ComputationJob, job_path: Path, result: QMResult) -> bool:
    """Whether a COMPLETED *job*'s output, within the grace period, ends in neither normal nor error termination."""
    if job.slurm_status != SlurmStatus.COMPLETED or result.checks.get("Termination", True) or job.time_end is None:
        return False
    end = job.time_end if job.time_end.tzinfo else job.time_end.replace(tzinfo=timezone.utc)
    if (datetime.now(timezone.utc) - end).total_seconds() >= OUTPUT_GRACE_SECONDS:
        return False
    try:
        with open(job_path / "output.out", "rb") as out:
            out.seek(max(0, out.seek(0, 2) - 4000))
            tail = out.read().decode("utf-8", errors="replace").lower()
    except OSError:
        return True
    return not any(marker in tail for marker in _ORCA_ERROR_MARKERS)


def _judge(
    session: Session, job: ComputationJob, task: ComputationTask, job_path: Optional[Path],
    qm_engine: OrcaParser, max_attempts: int,
) -> Optional[_Verdict]:
    """*job*'s outcome from its files, None to read them again next tick; reads only, so no write lock is held."""
    if job_path is None or not job_path.exists():
        return _Verdict(False, "Job path missing or does not exist")

    # A killed job's truncated files can make the parser raise: that fails this job only.
    try:
        result = qm_engine.check_output(
            job_path, _check_type(session, task), _imag_freq_tolerance(session, task),
        )
    except Exception as exc:  # noqa: BLE001 - deliberately broad
        logger.exception("Failed to parse output for job %d", job.id)
        return _Verdict(False, f"Output parsing failed: {type(exc).__name__}: {exc}"[:500])
    if _output_pending(job, job_path, result):
        logger.info("Job %d: COMPLETED, but output.out has no normal termination yet; reading it again", job.id)
        return None

    tolerance = _electron_count_tolerance(session, task)
    n = result.electron_count
    if result.success and tolerance is not None and n is not None and abs(n - round(n)) > tolerance:
        # A diffuse basis lets the SCF collapse onto DFT grid holes: converged, but far too low.
        logger.warning("Job %d: %.6f grid-integrated electrons, off an integer: SCF collapsed", job.id, n)
        return _Verdict(False, format_checks([ELECTRON_COUNT]), result)

    if not result.success:
        failed = [k for k, v in result.checks.items() if not v]
        # A SLURM OOM kill often leaves no ORCA message: the retry reads it from here.
        if job.slurm_status == "OUT_OF_MEMORY":
            failed.append("OUT_OF_MEMORY")
        if not (failed == [DENSITY_CUBES] and _accept_cube_miss(session, job, max_attempts)):
            return _Verdict(False, format_checks(failed), result)
        # Retried once already, or no retry left; the energy is fine.
        logger.warning(
            "Job %d: density cubes still missing or empty after a retry in %s (%s); "
            "accepting the job", job.id, job_path, ", ".join(OrcaParser.missing_cubes(job_path)),
        )

    xyz = xyz_error = ts_files = None
    if task.task_type == TaskType.optimization:
        try:
            xyz = _read_optimised_xyz(job_path)
        except Exception as exc:  # noqa: BLE001 - fails the job as a geometry extraction
            xyz_error = exc
    elif task.task_type.value.startswith("ts_"):
        try:
            ts_files = _read_ts_files(task, job_path)
        except Exception as exc:  # noqa: BLE001 - fails the job as a geometry extraction
            xyz_error = exc
    record = None
    if xyz_error is None:
        try:
            record = results.parse(session, task, job_path)
        except Exception:  # noqa: BLE001 - readers re-parse a job without a record
            logger.exception("Could not store the parsed results of job %d", job.id)
    return _Verdict(True, None, result, xyz, xyz_error, record, ts_files)


def _claim_finished(session: Session, job_id: int) -> bool:
    """Take the write lock for judging *job_id*; False when it is gone, judged or no longer finished."""
    return bool(session.exec(
        update(ComputationJob)
        .where(col(ComputationJob.id) == job_id, col(ComputationJob.success).is_(None),
               col(ComputationJob.slurm_status).in_(sorted(TERMINAL_SLURM_STATES)))
        .values(success=None)
        .execution_options(synchronize_session=False)
    ).rowcount)


def _read_optimised_xyz(job_path: Path) -> Optional[str]:
    """The optimised XYZ ORCA left in *job_path*, or None when there is none."""
    xyz_file = job_path / "input.xyz"
    if not xyz_file.exists():
        logger.error("Optimised XYZ not found at %s", xyz_file)
        return None
    return xyz_file.read_text(encoding="utf-8")


def _read_ts_files(task: ComputationTask, job_path: Path) -> dict:
    """The output file a ts_* job's geometry comes from (name -> text, None when missing)."""
    from autodft.engine.transition_states import OUTPUT_FILES

    name = OUTPUT_FILES.get(task.task_type)
    if name is None:
        return {}
    path = job_path / name
    return {name: path.read_text(encoding="utf-8") if path.exists() else None}


def _create_conformer_geometries(
    session: Session,
    task: ComputationTask,
    conformers: list[str],
    conformer_energies: Optional[list[float]] = None,
    conformer_degeneracies: Optional[list[Optional[int]]] = None,
    label_prefix: str = "conformer",
) -> None:
    """Store each conformer XYZ as a :class:`MoleculeGeometry` labelled ``{label_prefix}_{i}``.

    Its GOAT energy (kcal/mol above the minimum) goes to ``relative_energy``,
    never to the absolute-Eh ``energy``; without one, its rank in the
    energy-sorted ensemble stands in.
    """
    for i, xyz_data in enumerate(conformers):
        if conformer_energies is not None and i < len(conformer_energies):
            geom_energy = conformer_energies[i]
        else:
            geom_energy = float(i)
        geom = MoleculeGeometry(
            state_id=task.state_id,
            xyz_data=xyz_data,
            relative_energy=geom_energy,
            origin_task_id=task.id,
            label=f"{label_prefix}_{i}",
            degeneracy=conformer_degeneracies[i]
            if conformer_degeneracies is not None and i < len(conformer_degeneracies) else None,
        )
        session.add(geom)
        logger.debug(
            "Created conformer geometry %d for task %d", i, task.id,
        )


def _create_optimization_geometry(
    session: Session,
    task: ComputationTask,
    xyz_data: Optional[str],
    energy: Optional[float],
) -> None:
    """Store the optimised XYZ as a geometry; nothing without one."""
    if xyz_data is None:
        return
    geom = MoleculeGeometry(
        state_id=task.state_id,
        xyz_data=xyz_data,
        energy=energy,
        origin_task_id=task.id,
        label="optimised",
    )
    session.add(geom)
    session.flush()

    # Link output geometry to the task
    task.output_geometry_id = geom.id
    session.add(task)
    logger.debug("Created optimised geometry (id=%s) for task %d", geom.id, task.id)


# ======================================================================
# Step 3 -- Update task statuses based on job results
# ======================================================================

def _accept_cube_miss(session: Session, job: ComputationJob, max_attempts: int) -> bool:
    """Whether a cubes-only failure of *job* is accepted: its run's previous attempt
    failed on the cubes alone, or it was the run's last attempt."""
    task = session.get(ComputationTask, job.task_id)
    base = (task.retry_base or 0) if task is not None else 0
    if job.attempt - base >= max_attempts:
        return True
    previous = session.exec(
        select(ComputationJob)
        .where(ComputationJob.task_id == job.task_id,
               ComputationJob.attempt < job.attempt, ComputationJob.attempt > base)
        .order_by(col(ComputationJob.attempt).desc())
    ).first()
    return previous is not None and failed_checks(previous.fail_reason) == {DENSITY_CUBES}


def update_task_statuses(session: Session, max_attempts: int = 3) -> None:
    """Mark tasks successful if a job of the current run succeeded, failed if
    all its attempts are exhausted with failures."""

    pending_tasks = session.exec(
        select(ComputationTask).where(
            ComputationTask.status == TaskStatus.pending,
        )
    ).all()

    for task in pending_tasks:
        jobs = session.exec(
            select(ComputationJob).where(ComputationJob.task_id == task.id)
        ).all()

        if not jobs:
            continue

        # A success from before the last requeue/reset does not count.
        current = _current_run(task, jobs)
        if any(j.success is True for j in current):
            task.status = TaskStatus.successful
            # For optimization tasks, find the output geometry
            if task.task_type == TaskType.optimization and task.output_geometry_id is None:
                _set_output_geometry(session, task)
            # Singlepoint-type tasks never have followups
            if task.task_type.value.startswith("singlepoint"):
                task.has_followups = False
            task.updated_at = datetime.now(timezone.utc)
            session.add(task)
            logger.info("Task %d marked successful", task.id)
            continue

        # All judged (success is not None) and all failed, in the current run
        judged = [j for j in current if j.success is not None]
        if len(judged) >= max_attempts and all(j.success is False for j in judged):
            task.status = TaskStatus.failed
            task.updated_at = datetime.now(timezone.utc)
            session.add(task)
            logger.info("Task %d marked failed after %d attempts", task.id, len(judged))

    session.flush()


def _set_output_geometry(session: Session, task: ComputationTask) -> None:
    """Find the geometry produced by this task (lowest energy) and link it."""
    geom = session.exec(
        select(MoleculeGeometry)
        .where(MoleculeGeometry.origin_task_id == task.id)
        .order_by(col(MoleculeGeometry.energy).asc())
    ).first()
    if geom:
        task.output_geometry_id = geom.id


# ======================================================================
# Step 4 -- Start follow-up tasks
# ======================================================================

def start_followup_tasks(session: Session, settings: Settings) -> None:
    """For successful tasks with ``has_followups=True``: create the
    appropriate downstream tasks."""

    tasks = session.exec(
        select(ComputationTask).where(
            ComputationTask.status == TaskStatus.successful,
            ComputationTask.has_followups == True,  # noqa: E712
        )
    ).all()

    # Leave a task's has_followups set while its project is paused, so the
    # followups are created after the archive/export job finishes rather than
    # lost. See paused_project_names.
    paused = paused_project_names(session)
    if paused:
        tasks = [t for t in tasks if _task_project(session, t) not in paused]

    for task in tasks:
        if _molecule_is_archived(session, task):
            # Marked successful during its archive's wait; nothing can start a followup now.
            task.has_followups = False
            session.add(task)
            continue
        state = session.get(MoleculeState, task.state_id)
        if state is None:
            logger.error("Task %d references missing state %d", task.id, task.state_id)
            continue

        metadata = state_metadata(state)

        before = _count_tasks_depending_on(session, task.id)

        if task.task_type == TaskType.confsearch:
            _followup_confsearch(session, task, state, metadata)
        elif task.task_type == TaskType.optimization:
            _followup_optimization(session, task, state, metadata)
            _followup_categories(session, task, state, metadata)

        session.flush()
        created = _count_tasks_depending_on(session, task.id) - before

        # Mark follow-ups as consumed
        task.has_followups = False
        task.updated_at = datetime.now(timezone.utc)

        # A task that was supposed to spawn work and spawned none is a dead
        # end: has_followups is cleared and nothing ever revisits it, so the
        # state just stops with everything looking green. Fail it instead so
        # it is visible in the dashboard. Zero is only legitimate when the
        # downstream stage was not requested.
        if created == 0 and _followups_were_expected(task, metadata, state.description):
            logger.error(
                "Task %d (%s) completed but produced no follow-up tasks; "
                "marking it failed so the dead end is visible",
                task.id, task.task_type.value,
            )
            task.status = TaskStatus.failed

        session.add(task)

    session.flush()


def _count_tasks_depending_on(session: Session, task_id: int) -> int:
    """How many tasks currently hang off *task_id*."""
    return len(session.exec(
        select(ComputationTask.id).where(ComputationTask.depends_on_task_id == task_id)
    ).all())


def _followups_were_expected(
    task: ComputationTask, metadata: dict, description: str = "S0",
) -> bool:
    """Whether this task should have produced downstream work.

    False when the user explicitly turned the next stage off, in which case
    creating nothing is the correct outcome rather than a dead end.
    """
    if task.task_type == TaskType.confsearch:
        if not categories.request_flag(metadata, "request_optimization"):
            return False
        # Asking for zero conformers legitimately produces zero followups.
        for key, value in metadata.items():
            if key.startswith("max_conformers_") and not value:
                return False
        return True
    if task.task_type == TaskType.optimization:
        return bool(categories.request_flag(metadata, "request_singlepoint")
                    or category_followups(description, metadata))
    return False


def _followup_confsearch(
    session: Session,
    task: ComputationTask,
    state: MoleculeState,
    metadata: dict,
) -> None:
    """After a successful confsearch: create optimization tasks for each
    conformer geometry (up to ``max_conformers``)."""

    if not categories.request_flag(metadata, "request_optimization"):
        logger.info("Skipping optimization follow-up for task %d (not requested)", task.id)
        return

    # Older conformer rows hold their GOAT energy in energy.
    goat_energy = func.coalesce(col(MoleculeGeometry.relative_energy), col(MoleculeGeometry.energy))
    conformer_geoms = session.exec(
        select(MoleculeGeometry)
        .where(MoleculeGeometry.origin_task_id == task.id)
        .order_by(goat_energy.asc())
    ).all()

    max_key = f"max_conformers_{state.description}"
    max_conformers = metadata.get(max_key, conformer_selection.MAX_CONFORMERS_DEFAULT)
    window = metadata.get(conformer_selection.DIVERSITY_WINDOW)
    # States submitted before the floor keep every copy.
    floor = metadata.get(conformer_selection.DEDUP_RMSD)
    floor = None if floor is None else float(floor)
    xyzs = [g.xyz_data for g in conformer_geoms]
    energies = [(g.relative_energy if g.relative_energy is not None else g.energy) or 0.0 for g in conformer_geoms]
    picked = None
    if window is not None:
        picked = conformer_selection.diverse(xyzs, energies, max_conformers, float(window), floor)
    elif floor is not None:
        picked = conformer_selection.distinct(xyzs, energies, max_conformers, floor)
    if picked is None and (window is not None or floor is not None):
        logger.warning("Task %d: conformers not comparable; keeping the %d lowest", task.id, max_conformers)
    elif picked is not None:
        logger.info("Task %d: kept conformers %s (window %s kcal/mol, duplicate floor %s Å)",
                    task.id, [conformer_geoms[i].label for i in picked], window, floor)
    conformer_geoms = [conformer_geoms[i] for i in picked] if picked is not None else conformer_geoms[:max_conformers]

    opt_header_id = state.optimization_header_id
    if opt_header_id is None:
        logger.error("No optimization header for state %d", state.id)
        return

    for geom in conformer_geoms:
        opt_task = ComputationTask(
            task_type=TaskType.optimization,
            state_id=state.id,
            header_id=opt_header_id,
            input_geometry_id=geom.id,
            depends_on_task_id=task.id,
            has_followups=True,
            status=TaskStatus.created,
        )
        session.add(opt_task)
        logger.info(
            "Created optimization task for geometry %d (state %d)",
            geom.id, state.id,
        )


def _followup_optimization(
    session: Session,
    task: ComputationTask,
    state: MoleculeState,
    metadata: dict,
) -> None:
    """After a successful optimization: create singlepoint tasks and
    vertical excitation variants."""

    output_geom_id = task.output_geometry_id
    if output_geom_id is None:
        logger.error("Optimization task %d has no output geometry", task.id)
        return

    sp_header_id = state.singlepoint_header_id
    if sp_header_id is None:
        logger.error("No singlepoint header for state %d", state.id)
        return

    if not categories.request_flag(metadata, "request_singlepoint"):
        logger.info("Skipping singlepoint follow-up for task %d", task.id)
        return

    # Base singlepoint
    create_singlepoint_task(
        session, state.id, sp_header_id, output_geom_id,
        task.id, TaskType.singlepoint,
    )

    # Vertical excitation variants
    if not categories.request_flag(metadata, "request_singlepoint_vertical_excitations"):
        return
    # verticals_lowest_s0: S0's go on its lowest conformer alone, once S0 is finished (engine.s0_seed).
    if state.description == "S0" and metadata.get("verticals_lowest_s0"):
        return
    create_verticals(session, state, sp_header_id, output_geom_id, task.id)


# Vertical singlepoints per state description, in creation order.
_VERTICALS: dict[str, tuple[TaskType, ...]] = {
    "S0": (TaskType.singlepoint_vert_ox, TaskType.singlepoint_vert_red, TaskType.singlepoint_vert_spin_change),
    "S1": (TaskType.singlepoint_vert_ox, TaskType.singlepoint_vert_red),
    "T1": (TaskType.singlepoint_vert_spin_change,),
    "ox": (TaskType.singlepoint_vert_red,),
    "red": (TaskType.singlepoint_vert_ox,),
}


def create_verticals(
    session: Session,
    state: MoleculeState,
    sp_header_id: int,
    output_geom_id: int,
    opt_task_id: int,
) -> None:
    """The vertical singlepoints of one optimised conformer of *state*."""
    task_types = list(_VERTICALS.get(state.description, ()))
    # A vertical spin flip exists only for the singlet/triplet pair, not for a doublet reference.
    if TaskType.singlepoint_vert_spin_change in task_types and state.multiplicity not in (1, 3):
        task_types.remove(TaskType.singlepoint_vert_spin_change)
        if state.description == "S0":
            logger.info(
                "State %d (S0, multiplicity %d) is open-shell; skipping the "
                "vertical spin-change singlepoint", state.id, state.multiplicity,
            )
    atom = state_metadata(state).get(SINGLE_ATOM)
    if atom and atom - state.charge <= 1 and TaskType.singlepoint_vert_ox in task_types:
        # Oxidising a one-electron atom leaves no electrons.
        task_types.remove(TaskType.singlepoint_vert_ox)
    if atom and TaskType.singlepoint_vert_red in task_types:
        from autodft.engine.entrypoint_processor import full_shell

        if full_shell(atom, state.charge):
            # F- + e, Ar + e: the electron goes into the next shell, unbound.
            task_types.remove(TaskType.singlepoint_vert_red)
    for task_type in task_types:
        create_singlepoint_task(session, state.id, sp_header_id, output_geom_id, opt_task_id, task_type)


def category_followups(description: str, metadata: dict) -> list[TaskType]:
    """The category tasks a successful optimisation of this state gets, in creation order."""
    followups = []
    if categories.on_s0(description, metadata, categories.UVVIS):
        followups.append(TaskType.singlepoint_uvvis)
    if categories.on_s0(description, metadata, categories.NMR):
        followups.append(TaskType.singlepoint_nmr)
    # ESD states run a TDDFT/SOC singlepoint at their optimised geometry.
    if metadata.get("esd_role"):
        followups.append(TaskType.singlepoint_soc)
    return followups


def _followup_categories(
    session: Session,
    task: ComputationTask,
    state: MoleculeState,
    metadata: dict,
) -> None:
    """Opt-in category tasks of a successful optimisation.

    Created after the energy singlepoints, so they queue behind them.
    """
    if task.output_geometry_id is None or state.singlepoint_header_id is None:
        return
    for task_type in category_followups(state.description, metadata):
        create_singlepoint_task(
            session, state.id, state.singlepoint_header_id, task.output_geometry_id,
            task.id, task_type,
        )


def create_singlepoint_task(
    session: Session,
    state_id: int,
    header_id: int,
    input_geometry_id: int,
    depends_on_task_id: int,
    task_type: TaskType,
) -> ComputationTask:
    """Create a singlepoint-family task (has_followups=False)."""
    task = ComputationTask(
        task_type=task_type,
        state_id=state_id,
        header_id=header_id,
        input_geometry_id=input_geometry_id,
        depends_on_task_id=depends_on_task_id,
        has_followups=False,
        status=TaskStatus.created,
    )
    session.add(task)
    logger.info("Created %s task for state %d", task_type.value, state_id)
    return task


# ======================================================================
# Step 6a -- Create retry jobs for pending tasks with failed attempts
# ======================================================================

def _runnable(
    session: Session, tasks: list[ComputationTask], blocked_owners: Collection[str],
) -> list[ComputationTask]:
    """*tasks* that may get a job: not archived (files gone), not in a paused project, owner not breaker-blocked."""
    tasks = [t for t in tasks if not _molecule_is_archived(session, t)]
    paused = paused_project_names(session)
    if paused:
        tasks = [t for t in tasks if _task_project(session, t) not in paused]
    return _unblocked(session, tasks, blocked_owners)


def create_retry_jobs(
    session: Session, settings: Settings, write_files: bool,
    blocked_owners: Collection[str] = (),
) -> None:
    """For pending tasks with fewer than ``max_attempts`` failed jobs and
    no successful or in-flight jobs: create a new job attempt with
    failure-specific retry strategies applied. Each task that wrote commits on its own."""

    pending_tasks = session.exec(
        select(ComputationTask).where(
            ComputationTask.status == TaskStatus.pending,
        )
    ).all()

    for task_id in [t.id for t in _runnable(session, pending_tasks, blocked_owners)]:
        task = session.get(ComputationTask, task_id)
        if task is not None and task.status == TaskStatus.pending and _retry_task(session, task, settings, write_files):
            session.commit()


def _retry_task(session: Session, task: ComputationTask, settings: Settings, write_files: bool) -> bool:
    """Create *task*'s next attempt if its current run calls for one; True when it wrote (or claimed)."""
    max_attempts = settings.pipeline.max_attempts
    jobs = session.exec(
        select(ComputationJob).where(ComputationJob.task_id == task.id)
    ).all()

    # Skip if there are still in-flight jobs (success is None)
    if any(j.success is None for j in jobs):
        return False

    current_run = _current_run(task, jobs)
    failed_count = sum(1 for j in current_run if j.success is False)
    success_count = sum(1 for j in current_run if j.success is True)

    # Skip if already succeeded or exhausted
    if success_count > 0 or failed_count >= max_attempts:
        return False

    # Find the most recent failed job (this run) to get failure info
    last_failed = max(
        (j for j in current_run if j.success is False),
        key=lambda j: j.attempt,
        default=None,
    )

    reason = (last_failed.fail_reason or "") if last_failed is not None else ""
    checks = failed_checks(reason)
    # A functional without third derivatives, an S1 that collapses or dissociates, an xtb
    # without g-xTB, a NEB intermediate or flat path, or a request SLURM can never run fails identically every time.
    if checks == {"Excited Root"} or reason.startswith(UNSATISFIABLE) or checks & DETERMINISTIC_CHECKS:
        task.status = TaskStatus.failed
        task.updated_at = datetime.now(timezone.utc)
        session.add(task)
        logger.info("Task %d failed deterministically (%s); not retried", task.id, reason)
        return True

    next_attempt = (task.retry_base or 0) + failed_count + 1
    # The paused list was read at the step's start; an archive may have begun since.
    if not _claim_task(session, task, TaskStatus.pending):
        return True  # its UPDATE still opened a write
    # Per task: a retry reads earlier job folders, which may be gone; one raising task stops only itself.
    if not _build_job(session, task, next_attempt, settings, write_files, last_failed):
        return True
    logger.info(
        "Created retry job (attempt %d) for task %d",
        next_attempt, task.id,
    )
    return True


# ======================================================================
# Step 6b -- Start newly created tasks (create their first job)
# ======================================================================

def start_new_tasks(
    session: Session,
    settings: Settings,
    write_files: bool,
    blocked_owners: Collection[str] = (),
) -> None:
    """For tasks in ``created`` status: create the initial job, generate
    input files, and transition to ``pending``. Each task that wrote commits on its own."""

    tasks = session.exec(
        select(ComputationTask).where(
            ComputationTask.status == TaskStatus.created,
        ).order_by(ComputationTask.id.asc())  # type: ignore[union-attr]
    ).all()

    for task_id in [t.id for t in _runnable(session, tasks, blocked_owners)]:
        task = session.get(ComputationTask, task_id)
        if task is not None and _start_task(session, task, settings, write_files):
            session.commit()


def _start_task(session: Session, task: ComputationTask, settings: Settings, write_files: bool) -> bool:
    """Build *task*'s first job and mark it ``pending``; True when it wrote (or claimed)."""
    if not _claim_task(session, task, TaskStatus.created):
        return True  # an archive began since the paused list was read; its UPDATE still opened a write
    # Ensure task directory exists
    if not task.task_path:
        state = session.get(MoleculeState, task.state_id)
        if state is None:
            return True
        # Created with the job folder, inside its rollback.
        task.task_path = str(task_dir(settings.comp_data_path, state, task))

    # Per task: one task that raises must not discard the step for every molecule.
    if not _build_job(session, task, (task.retry_base or 0) + 1, settings, write_files):
        return True

    task.status = TaskStatus.pending
    task.updated_at = datetime.now(timezone.utc)
    session.add(task)
    logger.info("Task %d started (type=%s)", task.id, task.task_type.value)
    return True


# ======================================================================
# Step 7 -- Submit pending (unsubmitted) jobs to the scheduler
# ======================================================================

# Submissions between squeue polls inside one tick. Small enough that jobs
# SLURM starts immediately stop counting against the cap quickly, large
# enough that a few hundred submissions do not become a few hundred
# subprocesses.
_QUEUE_RECHECK_EVERY = 5


def submit_pending_jobs(
    session: Session, scheduler: Scheduler, settings: Settings,
    blocked_owners: Collection[str] = (),
) -> None:
    """Find jobs that have been created (no slurm_jobid, no slurm_status)
    and submit them to the scheduler.

    Submission keeps going until the SLURM queue holds
    ``priority * queue_slots_per_priority`` of *our own* waiting jobs, where
    *priority* comes from the entrypoint that created the molecule. This is
    the only throttle in the system: the REST API accepts every submission
    immediately, entrypoints buffer in the database, and the queue depth is
    regulated here rather than at the door.

    The cap counts jobs that are *waiting*. A job SLURM starts straight away
    is running, not queued, and must stop counting against it: submission
    keeps going until squeue actually reports that many of our jobs in PD.

    One tick is bounded by wall clock rather than by a job count, so a long
    submission run cannot starve status polling -- it yields and resumes on
    the next tick with the queue state it left behind.
    """
    from autodft.engine import submission_hold

    _release_claims(session)
    _resolve_paused_sbatch_failures(session, scheduler)
    held = submission_hold.read_state(settings.data_path)
    if held is not None:
        logger.info("Submission hold active (%s) -- not submitting jobs",
                    held.get("reason") or "no reason given")
        return

    # Our own waiting (PD) jobs only: the cap bounds the backlog, not what runs.
    queue_len, unscheduled = scheduler.get_pending_breakdown()
    if queue_len < 0:
        # squeue failed; submitting blind would flood the partition.
        logger.warning("Queue length unknown; deferring submissions to the next tick")
        return

    slots = max(1, settings.pipeline.queue_slots_per_priority)
    rows = _submission_rows(session, blocked_owners)
    deadline = monotonic() + max(1.0, settings.pipeline.max_submission_seconds_per_tick)

    # Between squeue polls the count grows optimistically; a re-read lets jobs SLURM
    # started at once stop counting, so the loop can fill an idle cluster.
    since_poll = 0
    sbatch_calls = sbatch_failures = 0
    rejected: list[tuple[ComputationJob, str]] = []
    # Ids now: a commit below expires the rows, and a rerun --task may delete one.
    job_ids = [job.id for job, _ in rows]

    for index, ((job, priority), job_id) in enumerate(zip(rows, job_ids)):
        if monotonic() >= deadline:
            logger.info(
                "Submission budget for this tick spent after %d job(s); "
                "%d left for the next one", index, len(rows) - index,
            )
            break

        if since_poll >= _QUEUE_RECHECK_EVERY:
            since_poll = 0
            fresh, unscheduled = scheduler.get_pending_breakdown()
            if fresh >= 0:
                queue_len = fresh

        cap = max(1, priority) * slots
        if queue_len >= cap:
            # Rows run by priority, so nothing after this one fits either.
            logger.info(
                "%d job(s) waiting for the cluster (+%d not yet scheduled); "
                "cap for priority %d is %d -- stopping submission "
                "(%d job(s) left for a later tick)",
                queue_len, unscheduled, priority, cap, len(rows) - index,
            )
            break

        if not _claim(session, job_id):
            continue  # deleted or judged since the tick began (rerun --task)

        result, called = _submit_job(session, scheduler, settings, job)
        sbatch_calls += called
        sbatch_failures += called and result is not None and not result.success
        if result is None:
            continue
        if result.success:
            queue_len += 1
            since_poll += 1
        elif result.rejected:
            rejected.append((job, result.error or ""))

    # Every sbatch of the tick failing points at the cluster, not at the scripts.
    outage = sbatch_calls >= 2 and sbatch_failures == sbatch_calls
    if outage:
        logger.warning("All %d sbatch calls failed this tick (every sbatch); "
                       "taken as a SLURM outage, no rejection is counted", sbatch_calls)
    _record_rejections(session, rejected, outage)
    session.flush()


def _submission_rows(
    session: Session, blocked_owners: Collection[str],
) -> list[tuple[ComputationJob, int]]:
    """Unsent jobs with their molecule's priority, highest first; within one, follow-up-unlocking
    work (confsearch, optimisation, ESD) before singlepoints, then oldest first."""
    singlepoint_types = [t for t in TaskType if t.value.startswith("singlepoint")]
    statement = (
        select(ComputationJob, col(Molecule.priority))
        .join(ComputationTask, col(ComputationTask.id) == col(ComputationJob.task_id))
        .join(MoleculeState, col(MoleculeState.id) == col(ComputationTask.state_id))
        .join(Molecule, col(Molecule.id) == col(MoleculeState.molecule_id))
        .where(
            *UNSENT,
            col(Molecule.archived).is_(False),
        )
        .order_by(
            col(Molecule.priority).desc(),
            case((col(ComputationTask.task_type).in_(singlepoint_types), 1), else_=0),
            col(ComputationJob.id).asc(),
        )
    )
    # Not a paused project's (an archive/export is in flight), nor a tripped owner's.
    paused = paused_project_names(session)
    if paused:
        statement = statement.where(col(Molecule.project_name).notin_(sorted(paused)))
    if blocked_owners:
        statement = statement.where(circuit_breaker.not_owned_by(session, blocked_owners))
    return session.exec(statement).all()


def _fail_submission(session: Session, job: ComputationJob, reason: str) -> None:
    """Record a job that cannot be submitted as a failed attempt, committed on its own."""
    logger.error("Job %d: %s", job.id, reason)
    job.success = False
    job.slurm_status = None
    job.fail_reason = reason[:500]
    job.time_end = datetime.now(timezone.utc)
    session.add(job)
    session.commit()


def _submit_job(
    session: Session, scheduler: Scheduler, settings: Settings, job: ComputationJob,
) -> tuple[Optional[SubmitResult], bool]:
    """Submit one claimed job: ``(result, whether sbatch ran)``; result None when it was failed or deferred."""
    if job.job_path is None:
        _fail_submission(session, job, "No job_path recorded; input files were never generated")
        return None, False
    submit_script = Path(job.job_path) / "submit.cmd"
    if not submit_script.exists():
        _fail_submission(session, job, f"Submit script missing: {submit_script}")
        return None, False

    adopted = None
    # Any failed sbatch may still have been accepted.
    if (job.fail_reason or "").startswith(SBATCH_FAILED):
        try:
            adopted = scheduler.find_submitted(submit_script)
        except Exception:  # noqa: BLE001 - resubmitting blind could run the job twice
            logger.exception("Job %d: SLURM lookup of an earlier sbatch failed; "
                             "deferring to the next tick", job.id)
            job.slurm_status = None
            session.add(job)
            return None, False

    called = adopted is None
    if adopted is not None:
        logger.warning("Job %d: adopting SLURM job %s from an sbatch that reported failure",
                       job.id, adopted)
        result = SubmitResult(success=True, job_id=adopted)
    else:
        result = scheduler.submit(submit_script)
    if result.success:
        job.slurm_jobid = int(result.job_id)  # type: ignore[arg-type]
        job.slurm_status = SlurmStatus.PENDING
        job.time_start = datetime.now(timezone.utc)
        job.fail_reason = None
        session.add(job)
        # At once: a rollback would leave a SLURM job no row points at, and a second sbatch of it.
        session.commit()
        logger.info("Job %d submitted (slurm_jobid=%s)", job.id, result.job_id)
    elif not result.rejected:
        # Usually transient (slurmctld restart, socket timeout, QOS limit): no attempt is spent.
        logger.error("Job %d: sbatch failed (will retry): %s", job.id, result.error)
        job.slurm_status = None
        job.fail_reason = f"{_SBATCH_RETRYING}: {result.error}"[:500]
        session.add(job)
    return result, called


def _record_rejections(session: Session, rejected: list[tuple[ComputationJob, str]], outage: bool) -> None:
    """Count each sbatch rejection; a few on the same script cost an attempt. An outage counts none."""
    for job, error in rejected:
        job.slurm_status = None
        previous = _SBATCH_REJECTED.match(job.fail_reason or "")
        rejections = (int(previous.group(1)) if previous else 0) + (not outage)
        if rejections >= MAX_SBATCH_REJECTIONS:
            _fail_submission(session, job, f"sbatch rejected {rejections} times: {error}")
            continue
        if rejections:
            logger.error("Job %d: sbatch rejected (%d/%d, will retry): %s",
                         job.id, rejections, MAX_SBATCH_REJECTIONS, error)
            job.fail_reason = (
                f"{SBATCH_FAILED} (rejected {rejections}/{MAX_SBATCH_REJECTIONS}, "
                f"retrying): {error}"
            )[:500]
        else:
            job.fail_reason = f"{_SBATCH_RETRYING}: {error}"[:500]
        session.add(job)


def _claim(session: Session, job_id: int) -> bool:
    """Mark an unsent job SUBMITTING and commit; False when it is gone, no longer unsent or paused."""
    claimed = session.exec(
        update(ComputationJob)
        .where(
            col(ComputationJob.id) == job_id,
            *UNSENT,
            _unpaused(ComputationJob.task_id),
        )
        .values(slurm_status=SlurmStatus.SUBMITTING.value)
        .execution_options(synchronize_session=False)
    ).rowcount
    session.commit()
    return bool(claimed)


def _resolve_paused_sbatch_failures(session: Session, scheduler: Scheduler) -> None:
    """Look up a paused project's jobs an sbatch that reported failure may have got accepted.

    The pause refuses their claim, so the adoption below never runs for them; the archive
    waits for these. Found: adopted. Not found: no longer possibly sent. Lookup failed: left.
    """
    paused = paused_project_names(session)
    if not paused:
        return
    jobs = session.exec(
        select(ComputationJob)
        .join(ComputationTask, col(ComputationTask.id) == col(ComputationJob.task_id))
        .join(MoleculeState, col(MoleculeState.id) == col(ComputationTask.state_id))
        .join(Molecule, col(Molecule.id) == col(MoleculeState.molecule_id))
        .where(
            col(Molecule.project_name).in_(sorted(paused)),
            *UNSENT,
            col(ComputationJob.fail_reason).startswith(SBATCH_FAILED),
        )
    ).all()
    for job in jobs:
        try:
            adopted = (scheduler.find_submitted(Path(job.job_path) / "submit.cmd")
                       if job.job_path else None)
        except Exception:  # noqa: BLE001 - left possibly sent; the archive keeps waiting
            logger.exception("Job %d: SLURM lookup of an earlier sbatch failed", job.id)
            continue
        if adopted is not None:
            logger.warning("Job %d: adopting SLURM job %s from an sbatch that reported failure",
                           job.id, adopted)
            job.slurm_jobid = int(adopted)
            job.slurm_status = SlurmStatus.PENDING
            job.time_start = datetime.now(timezone.utc)
            job.fail_reason = None
        else:
            job.fail_reason = f"{_NOT_ACCEPTED} {job.fail_reason}"[:500]
        session.add(job)
        session.commit()


def _unpaused(task_id: ColumnElement[int] | int) -> ColumnElement[bool]:
    """SQL: task *task_id*'s project has no archive/export job running."""
    return ~exists().where(
        col(ComputationTask.id) == task_id,
        col(MoleculeState.id) == col(ComputationTask.state_id),
        col(Molecule.id) == col(MoleculeState.molecule_id),
        col(ProjectJob.qualified_name) == col(Molecule.project_name),
        ProjectJob.status == ProjectJobStatus.running,
    )


def _claim_task(session: Session, task: ComputationTask, status: TaskStatus) -> bool:
    """Take the write lock for building *task*'s job; False when it left *status* or its project is paused."""
    return bool(session.exec(
        update(ComputationTask)
        .where(col(ComputationTask.id) == task.id, ComputationTask.status == status,
               _unpaused(task.id))
        .values(updated_at=datetime.now(timezone.utc))
        .execution_options(synchronize_session=False)
    ).rowcount)


def _release_claims(session: Session) -> None:
    """Claims a crash or a failed step left: the next submission looks them up in SLURM first."""
    for job in session.exec(
        select(ComputationJob).where(
            ComputationJob.slurm_status == SlurmStatus.SUBMITTING.value,
            col(ComputationJob.slurm_jobid).is_(None),
            col(ComputationJob.success).is_(None),
        )
    ).all():
        logger.warning("Job %d: claimed for sbatch by an interrupted tick; looking it up first", job.id)
        job.slurm_status = None
        if not (job.fail_reason or "").startswith(SBATCH_FAILED):
            job.fail_reason = f"{_SBATCH_RETRYING}: interrupted during submission"
        session.add(job)
    session.flush()


# ======================================================================
# Helpers -- job creation & input file generation
# ======================================================================

def state_dir(base_path: Path, molecule_id: int, state_id: int, description: str) -> Path:
    """A state's folder under *base_path* (the comp_data path)."""
    return base_path / f"mol_{molecule_id}" / f"state_{state_id}_{description}"


def task_dir(base_path: Path, state: MoleculeState, task: ComputationTask) -> Path:
    """*task*'s folder in its state's ``tasks``."""
    return state_dir(base_path, state.molecule_id, state.id, state.description) / "tasks" \
        / f"{task.id}_{task.task_type.value}"


def _current_run(task: ComputationTask, jobs: list[ComputationJob]) -> list[ComputationJob]:
    """*task*'s jobs since its last requeue; earlier runs no longer count."""
    base = task.retry_base or 0
    return [j for j in jobs if j.attempt > base]


def _molecule_is_archived(session: Session, task: ComputationTask) -> bool:
    """True when the task's molecule has been archived (raw files removed)."""
    state = session.get(MoleculeState, task.state_id)
    if state is None:
        return False
    molecule = session.get(Molecule, state.molecule_id)
    return bool(molecule is not None and molecule.archived)


def paused_project_names(session: Session) -> set[str]:
    """Projects with a background archive/export job in flight.

    While such a job runs, the controller must not advance that project's
    tasks -- create followups, start or retry jobs, or submit them. A
    destructive archive is deleting the project's comp_data tree and a running
    calculation writing into it (or a new job recreating it) would race the
    ``rmtree``. The set is normally empty, so the per-task filtering below is
    skipped entirely in the common case.
    """
    return set(
        session.exec(
            select(ProjectJob.qualified_name).where(
                ProjectJob.status == ProjectJobStatus.running
            )
        ).all()
    )


def _unblocked(
    session: Session, tasks: list[ComputationTask], blocked_owners: Collection[str],
) -> list[ComputationTask]:
    """*tasks* without those of an owner whose circuit breaker has tripped."""
    if not blocked_owners:
        return tasks
    return [t for t in tasks
            if circuit_breaker.project_owner(_task_project(session, t)) not in blocked_owners]


def _task_project(session: Session, task: ComputationTask) -> Optional[str]:
    """The project name a task belongs to, via its state's molecule."""
    state = session.get(MoleculeState, task.state_id)
    if state is None:
        return None
    molecule = session.get(Molecule, state.molecule_id)
    return molecule.project_name if molecule is not None else None


def _build_job(
    session: Session,
    task: ComputationTask,
    attempt: int,
    settings: Settings,
    write_files: bool,
    previous_failed_job: Optional[ComputationJob] = None,
) -> bool:
    """Build *task*'s job *attempt*; True on success.

    A build that raises costs no attempt but counts towards
    :data:`MAX_BUILD_FAILURES`, after which the task fails with the last error.
    A :class:`TaskCannotRun` fails it at once.
    """
    try:
        _create_job_for_task(session, task, attempt, settings,
                             write_files=write_files, previous_failed_job=previous_failed_job)
    except Exception as exc:  # noqa: BLE001 - one bad task must not stop the rest
        reason = None
        if isinstance(exc, TaskCannotRun):
            reason = str(exc)
        else:
            logger.exception("Failed to build job (attempt %d) for task %d", attempt, task.id)
            task.build_failures = (task.build_failures or 0) + 1
            if task.build_failures >= MAX_BUILD_FAILURES:
                reason = f"Job build failed {task.build_failures} times: {type(exc).__name__}: {exc}"
        if reason is not None:
            # The reason lives on a folderless failed job.
            session.add(ComputationJob(
                task_id=task.id, attempt=attempt, success=False,
                fail_reason=reason[:500], time_end=datetime.now(timezone.utc),
            ))
            task.status = TaskStatus.failed
            task.build_failures = 0
            logger.error("Task %d: %s", task.id, reason)
        task.updated_at = datetime.now(timezone.utc)
        session.add(task)
        return False
    if task.build_failures:
        task.build_failures = 0
        session.add(task)
    return True


def _create_job_for_task(
    session: Session,
    task: ComputationTask,
    attempt: int,
    settings: Settings,
    write_files: bool = False,
    previous_failed_job: Optional[ComputationJob] = None,
) -> ComputationJob:
    """Create a :class:`ComputationJob` record for *task* and, with *write_files*, its input files.

    All or nothing: if anything raises, the row is rolled back and the job
    folder removed before the exception propagates.

    Args:
        previous_failed_job: The most recent failed job for this task,
            used to apply failure-specific retry strategies.
    """

    # Determine job directory
    task_path = Path(task.task_path) if task.task_path else None
    if task_path is None:
        logger.error("Task %d has no task_path", task.id)
        raise ValueError(f"Task {task.id} has no task_path")

    # pysqlite sends no BEGIN for a SAVEPOINT, whose RELEASE would then commit
    # the job on its own; this write opens the real transaction first.
    task.updated_at = datetime.now(timezone.utc)
    session.add(task)
    session.flush()

    job_dir: Optional[Path] = None
    try:
        with session.begin_nested():
            job = ComputationJob(
                task_id=task.id,
                attempt=attempt,
            )
            session.add(job)
            session.flush()  # get job.id

            job_dir = task_path / f"job_{job.id}"
            job_dir.mkdir(parents=True, exist_ok=True)
            job.job_path = str(job_dir)
            session.add(job)

            if write_files:
                _generate_job_files(
                    session, job, task, settings, attempt,
                    previous_failed_job=previous_failed_job,
                )

            session.flush()
    except BaseException:
        if job_dir is not None:
            shutil.rmtree(job_dir, ignore_errors=True)
        raise
    return job


# Failures whose last geometry is no place to restart: a collapsed S1, an SCF failed at a possibly
# runaway geometry, a saddle point (the perturbation retry reads that one itself).
_RESTART_FROM_SEED = frozenset({"Excited Root", "SCF Convergence", "Imaginary Frequencies"})


def _restart_geometry(failed: ComputationJob, seed_xyz: str) -> str:
    """Where a retried optimisation starts: the failed attempt's last geometry, else the seed.

    ORCA rewrites ``input.xyz`` every cycle and the job script copies it back,
    so a crash or stall resumes where it stopped.
    """
    if failed_checks(failed.fail_reason) & _RESTART_FROM_SEED or not failed.job_path:
        return seed_xyz
    try:
        last = (Path(failed.job_path) / "input.xyz").read_text(encoding="utf-8")
    except OSError:
        return seed_xyz
    seed_atoms, last_atoms = _xyz_atoms(seed_xyz), _xyz_atoms(last)
    if not last_atoms or last_atoms != seed_atoms:
        return seed_xyz
    return last


def _xyz_atoms(xyz_data: str) -> Optional[list[str]]:
    """The element sequence of an XYZ block with numeric coordinates, else None."""
    lines = xyz_data.strip().splitlines()
    try:
        count = int(lines[0])
        rows = [line.split() for line in lines[2:2 + count]]
        if len(rows) != count or any(len(r) < 4 for r in rows):
            return None
        for r in rows:
            [float(v) for v in r[1:4]]
    except (ValueError, IndexError):
        return None
    return [r[0] for r in rows]


class TaskCannotRun(Exception):
    """A job build that would fail the same way on every attempt; its task fails at once."""


class _RenderedJob(NamedTuple):
    input_text: str
    submit_text: str
    charge: int
    multiplicity: int
    # The %maxcore --mem was sized from: the header's, else the stage's.
    mem_per_core: int
    # A rate job's inputs_json record and Hessians (file name -> source); None otherwise.
    rate_record: Optional[dict] = None
    hessians: Optional[dict[str, Path]] = None
    # A ts_* job's files written next to input.inp (name -> text).
    extra_files: Optional[dict[str, str]] = None


def render_job_input(
    session: Session, settings: Settings, task: ComputationTask, state: MoleculeState,
    *, job: Optional[ComputationJob] = None,
) -> tuple[str, str]:
    """(input.inp, submit.cmd) a fresh job of *task* gets; writes nothing.

    Without *job* the submit script names a placeholder job directory.
    Raises :class:`TaskCannotRun` when the input cannot be built.
    """
    rendered = _render_job(session, settings, task, state, job)
    return rendered.input_text, rendered.submit_text


def _render_job(
    session: Session, settings: Settings, task: ComputationTask, state: MoleculeState,
    job: Optional[ComputationJob],
) -> _RenderedJob:
    """*task*'s input and submit script from its header, state metadata and stage config."""
    from autodft.qm.orca.input_generator import render_orca_input, render_submit_script

    try:
        charge, multiplicity = get_job_charge_multiplicity(task.task_type, state)
    except ValueError as exc:
        raise TaskCannotRun(f"Cannot resolve charge/multiplicity: {exc}") from exc
    header = session.get(ComputationHeader, task.header_id)
    if header is None:
        raise TaskCannotRun(f"Header {task.header_id} not found")
    header_text = header.header_text

    metadata = state_metadata(state)
    if "advanced" in metadata:
        # Advanced settings render onto the method-only header before anything composes it.
        from autodft.qm.orca.advanced import render_settings, stage_for
        from autodft.qm.orca.blocks import is_tight_optimization

        stage = stage_for(task.task_type.value)
        # The xTB stages (ts_endpoints, ts_neb) have no Advanced settings.
        if stage is not None:
            floor = "Tight" if is_tight_optimization(task.task_type.value, metadata) else None
            header_text = render_settings(header_text, metadata["advanced"][stage], stage, geom_floor=floor)

    record: Optional[dict] = None
    hessians: Optional[dict[str, Path]] = None
    extra_files: Optional[dict[str, str]] = None
    extra_inputs: Optional[list[str]] = None
    if task.task_type.value.startswith("esd_"):
        # Rate jobs are built from other tasks' results and Hessians.
        from autodft.engine.photophysics import rate_job_input
        from autodft.qm.orca.esd_inputs import EsdInputError

        try:
            header_text, record, hessians = rate_job_input(session, task, state, header_text)
        except (OSError, KeyError, ValueError) as exc:  # EsdInputError is a ValueError
            detail = str(exc) if isinstance(exc, EsdInputError) else f"{type(exc).__name__}: {exc}"
            raise TaskCannotRun(f"ESD inputs: {detail}") from exc
        extra_inputs = list(hessians)
    elif task.task_type.value.startswith("ts_"):
        # Transition-state jobs: the stage's input from the reaction (engine/transition_states).
        from autodft.engine import transition_states

        try:
            ts = transition_states.job_input(session, settings, task, state, header_text)
        except (KeyError, IndexError, TypeError, ValueError) as exc:  # TsInputError, HeaderConflict: ValueErrors
            raise TaskCannotRun(f"TS inputs: {exc}") from exc
        header_text, extra_files, hessians = ts.header_text, ts.extra_files, ts.hessians or None
        extra_inputs = ts.staged or None
    else:
        # Category tasks add their own blocks; every other type runs the
        # header verbatim.
        from autodft.qm.orca.blocks import HeaderConflict, compose_header

        if _runs_nbo(state, task):
            unavailable = categories.nbo_unavailable(settings)
            if unavailable:
                raise TaskCannotRun(unavailable)
        try:
            header_text = compose_header(
                task.task_type.value, header_text, metadata, multiplicity=multiplicity,
            )
        except HeaderConflict as exc:
            raise TaskCannotRun(str(exc)) from exc

    if _is_atom_frequency(state, task):
        from autodft.qm.orca.blocks import frequency_of

        header_text = frequency_of(header_text)

    trailer = ""
    if task.task_type == TaskType.singlepoint_nmr:
        from autodft.qm.orca.blocks import nmr_trailer

        trailer = nmr_trailer(metadata)
    input_text = render_orca_input(header_text, charge, multiplicity, trailer)

    # Cores and memory from the header, else the stage config.
    nprocs, mem_per_core = parse_resources_from_header(header_text)
    computed = record.get("computed") if record is not None else None
    stage_config = _get_stage_config(settings, task.task_type, state, computed)
    if nprocs is None:
        nprocs = stage_config.default_nprocs
    if mem_per_core is None:
        mem_per_core = stage_config.default_mem_per_core

    if job is not None:
        job_path, job_name = Path(job.job_path), f"autodft_{job.id}_{task.task_type.value}"
    else:
        job_path, job_name = Path(task.task_path or ".") / "job_N", f"autodft_N_{task.task_type.value}"
    orca = settings.orca
    try:
        orca_path = versions.binary(settings, versions.of(metadata))
    except ValueError as exc:
        raise TaskCannotRun(str(exc)) from exc
    submit_text = render_submit_script(
        job_path=job_path,
        job_name=job_name,
        nprocs=nprocs,
        mem_per_core=mem_per_core,
        time_limit=stage_config.time_limit,
        partition=settings.slurm.partition,
        nice=settings.slurm.nice,
        orca_path=orca_path,
        orca_extra_args=orca.extra_args,
        nbo_exe=orca.nbo_exe,
        mpi_env=orca.mpi_env,
        tmp_dir=orca.tmp_dir,
        keep_wavefunction=_is_reactivity(state, task) or orca.keep_wavefunction,
        keep_densities=orca.keep_densities,
        # Every optimisation, so ESD can be added later (Extend); the TS Hessians.
        keep_hessian=task.task_type in (TaskType.optimization, TaskType.ts_neb, TaskType.ts_opt),
        keep_cubes=_keeps_cubes(state, task),
        runs_nbo=_runs_nbo(state, task),
        # Its log names how much memory per rank an MP2 response lacked.
        keep_mp2resp=task.task_type == TaskType.singlepoint_nmr,
        keep_esd_files=task.task_type.value.startswith("esd_"),
        keep_neb_files=task.task_type == TaskType.ts_neb,
        extra_inputs=extra_inputs,
        stall_minutes=orca.stall_minutes,
        sync_minutes=orca.sync_output_minutes,
    )
    return _RenderedJob(input_text, submit_text, charge, multiplicity, mem_per_core, record, hessians, extra_files)


def _generate_job_files(
    session: Session,
    job: ComputationJob,
    task: ComputationTask,
    settings: Settings,
    attempt: int,
    previous_failed_job: Optional[ComputationJob] = None,
) -> None:
    """Write *job*'s input.inp, input.xyz and submit.cmd; a retry gets its strategies applied.

    Raises :class:`TaskCannotRun` when the input can never be built (missing state or
    geometry, an unresolvable charge, a header conflict, NBO unavailable).
    """
    job_path = Path(job.job_path)

    state = session.get(MoleculeState, task.state_id)
    if state is None:
        raise TaskCannotRun(f"State {task.state_id} not found")
    rendered = _render_job(session, settings, task, state, job)

    geom = session.get(MoleculeGeometry, task.input_geometry_id)
    if geom is None:
        raise TaskCannotRun(f"Input geometry {task.input_geometry_id} not found")

    xyz_data = geom.xyz_data
    if task.task_type == TaskType.optimization and previous_failed_job is not None:
        xyz_data = _restart_geometry(previous_failed_job, xyz_data)

    if rendered.hessians is not None:
        from autodft.engine.photophysics import copy_rate_hessians

        try:
            copy_rate_hessians(rendered.hessians, job_path)
        except OSError as exc:
            # Possibly the file system's: this attempt fails, the next may stage them.
            what = "TS" if task.task_type.value.startswith("ts_") else "ESD"
            return _fail_job(session, job, f"{what} inputs: {type(exc).__name__}: {exc}")
        if rendered.rate_record is not None:
            task.inputs_json = json.dumps(rendered.rate_record)
            session.add(task)

    job_path.mkdir(parents=True, exist_ok=True)
    (job_path / "input.inp").write_text(rendered.input_text, encoding="utf-8")
    (job_path / "input.xyz").write_text(xyz_data, encoding="utf-8")
    (job_path / "submit.cmd").write_text(rendered.submit_text, encoding="utf-8")
    for name, text in (rendered.extra_files or {}).items():
        (job_path / name).write_text(text, encoding="utf-8")

    if attempt > 1 and previous_failed_job is not None:
        actions = _apply_retry_modifications(
            session, job_path, task, previous_failed_job, attempt,
            rendered.charge, rendered.multiplicity, settings, default_maxcore=rendered.mem_per_core,
        )
        job.retry_actions = json.dumps(actions)
        session.add(job)


def _fail_job(session: Session, job: ComputationJob, reason: str) -> None:
    """Mark *job* failed, as an attempt, before it was submitted."""
    logger.error("Job %d: %s", job.id, reason)
    job.success = False
    job.fail_reason = reason[:500]
    job.time_end = datetime.now(timezone.utc)
    session.add(job)
    session.flush()


def get_job_charge_multiplicity(
    task_type: TaskType, state: MoleculeState,
) -> tuple[int, int]:
    """Return the correct (charge, multiplicity) for a job.

    For vertical excitation tasks, the charge/multiplicity differs from
    the state's base values:
    - vert_ox: charge + 1, altered multiplicity
    - vert_red: charge - 1, altered multiplicity
    - vert_spin_change: same charge, flip singlet <-> triplet
    """
    charge = state.charge
    multiplicity = state.multiplicity

    if task_type in (TaskType.singlepoint_vert_ox, TaskType.singlepoint_vert_red):
        from autodft.engine.entrypoint_processor import altered_multiplicity

        new_charge = charge + (1 if task_type == TaskType.singlepoint_vert_ox else -1)
        return new_charge, altered_multiplicity(multiplicity, charge, new_charge,
                                                state_metadata(state).get(SINGLE_ATOM))

    elif task_type == TaskType.singlepoint_vert_spin_change:
        # Singlet <-> triplet only; creation is gated the same way, so anything else is a stray task.
        if multiplicity == 1:
            return charge, 3
        if multiplicity == 3:
            return charge, 1
        raise ValueError(
            f"vert_spin_change is only defined for a singlet or triplet state; "
            f"state {state.id} has multiplicity {multiplicity}"
        )

    # SOC TDDFT and every ESD rate job run from the closed-shell singlet
    # reference, also on the T1 state.
    if task_type == TaskType.singlepoint_soc or task_type.value.startswith("esd_"):
        return charge, 1

    return charge, multiplicity


def parse_resources_from_header(header_text: str) -> tuple[Optional[int], Optional[int]]:
    """``(nprocs, mem_per_core)`` a header sets (``%pal``/``! PALn``, ``%maxcore``); None where it sets none."""
    return resources.header_nprocs(header_text), resources.maxcore(header_text)


def _job_resources(input_text: str, submit_text: str) -> tuple[Optional[int], ...]:
    """(%maxcore, %pal nprocs, --ntasks-per-node, --mem) of a job's files."""
    return (resources.maxcore(input_text), resources.pal_nprocs(input_text),
            resources.ntasks(submit_text), resources.mem(submit_text))


def _read_job_files(job_path: Optional[str], *names: str) -> Optional[tuple[str, ...]]:
    """The text of *names* in a job folder; None when one can't be read."""
    if not job_path:
        return None
    try:
        return tuple((Path(job_path) / name).read_text(encoding="utf-8") for name in names)
    except (OSError, UnicodeDecodeError):
        return None


def _job_dir_resources(job_path: Optional[str]) -> Optional[tuple[Optional[int], ...]]:
    """:func:`_job_resources` of a job folder; None when its files can't be read."""
    files = _read_job_files(job_path, "input.inp", "submit.cmd")
    return _job_resources(*files) if files is not None else None


def _rerun_key(input_text: str, submit_text: str, xyz: str) -> tuple:
    """What a job runs, without the job's own folder and name in its submit script."""
    time = re.search(r"#SBATCH --time=(\S+)", submit_text)
    return input_text, xyz, _job_resources(input_text, submit_text), time.group(1) if time else None


def _repeats_unchanged(prior_failures: list[ComputationJob], new_key: tuple) -> bool:
    """Whether the retry would rerun the last failed job unchanged, that job having been an
    unchanged rerun failing the same checks already."""
    if len(prior_failures) < 2:
        return False
    before, last = prior_failures[-2:]
    reason = last.fail_reason or ""
    if reason != before.fail_reason or not reason.startswith("[") or failed_checks(reason) & RERUN_AS_IS:
        return False
    keys = [_read_job_files(job.job_path, "input.inp", "submit.cmd", "input.xyz") for job in (before, last)]
    return None not in keys and _rerun_key(*keys[0]) == _rerun_key(*keys[1]) == new_key


def _apply_retry_modifications(
    session: Session,
    job_path: Path,
    task: ComputationTask,
    failed_job: ComputationJob,
    attempt: int,
    charge: int,
    multiplicity: int,
    settings: Settings,
    default_maxcore: int = 1000,
) -> list[dict]:
    """Rewrite the job's generated input/submit files with the retry strategies of its run's failures.

    *default_maxcore* is the %maxcore that sized --mem for an input without one.
    Returns what each strategy changed, in order ([] when nothing did or the files are missing).
    Raises :class:`TaskCannotRun` when the result would rerun a failure unchanged again.
    """
    from autodft.qm.orca.retry import FailureInfo, PerturbImaginaryMode, apply_retry_strategies, build_strategies

    input_file, submit_file = job_path / "input.inp", job_path / "submit.cmd"
    if not input_file.exists() or not submit_file.exists():
        logger.warning("Cannot apply retry strategies: files missing in %s", job_path)
        return []
    input_content = input_file.read_text(encoding="utf-8")
    submit_content = submit_file.read_text(encoding="utf-8")

    # Every failure of the run, oldest first: the files are regenerated from the header each time.
    prior_failures = session.exec(
        select(ComputationJob)
        .where(
            ComputationJob.task_id == task.id,
            col(ComputationJob.success).is_(False),
            ComputationJob.attempt > (task.retry_base or 0),
        )
        .order_by(col(ComputationJob.attempt).asc())
    ).all() or [failed_job]
    # Missing cubes are a plotting hiccup: rerun unchanged, never escalate.
    prior_failures = [p for p in prior_failures if failed_checks(p.fail_reason) != {DENSITY_CUBES}]
    if not prior_failures:
        return []

    def failure(job: ComputationJob) -> FailureInfo:
        return FailureInfo(
            fail_reason=job.fail_reason or "", previous_job_path=job.job_path or "",
            attempt=attempt - (task.retry_base or 0), charge=charge, multiplicity=multiplicity,
            default_maxcore=default_maxcore,
        )

    strategies = build_strategies(settings)
    # The perturbation rewrites the geometry from one failed job's files: once, from the latest.
    replayable = [s for s in strategies if not isinstance(s, PerturbImaginaryMode)]
    perturbations = [s for s in strategies if isinstance(s, PerturbImaginaryMode)]
    task_type = task.task_type.value
    actions: list[dict] = []
    for prior in prior_failures:
        unchanged = (input_content, submit_content)
        input_content, submit_content = apply_retry_strategies(
            task_type, failure(prior), input_content, submit_content, strategies=replayable, actions=actions,
        )
    latest = prior_failures[-1]
    # At its cap the MP2 response retry would rerun the failed job's resources;
    # the replay's own step decides only when that job's files are gone.
    if MP2_RESPONSE_MEMORY in failed_checks(latest.fail_reason):
        ran = _job_dir_resources(latest.job_path)
        if (_job_resources(input_content, submit_content) == ran if ran is not None
                else (input_content, submit_content) == unchanged):
            raise TaskCannotRun(MP2_CAP_REACHED)
    if perturbations:
        input_content, submit_content = apply_retry_strategies(
            task_type, failure(latest), input_content, submit_content, strategies=perturbations, actions=actions,
        )

    # No strategy for this failure: one unchanged rerun, then the task fails.
    xyz = (job_path / "input.xyz").read_text(encoding="utf-8") if (job_path / "input.xyz").exists() else ""
    key = _rerun_key(input_content, submit_content, xyz)
    checks = failed_checks(latest.fail_reason)
    if checks and checks <= NO_UNCHANGED_RERUN:
        # OptTS overwrites input.xyz; its retries start from the task's geometry again.
        ran = _read_job_files(latest.job_path, "input.inp", "submit.cmd")
        if ran is not None and _rerun_key(*ran, xyz) == key:
            raise TaskCannotRun(f"{latest.fail_reason} and the retry would rerun it unchanged")
    if _repeats_unchanged(prior_failures, key):
        raise TaskCannotRun(f"{latest.fail_reason} again after an unchanged rerun")

    input_file.write_text(input_content, encoding="utf-8")
    submit_file.write_text(submit_content, encoding="utf-8")
    logger.info(
        "Applied retry strategies for job in %s (attempt %d) accumulating %s", job_path, attempt,
        [f"attempt {p.attempt}: {p.fail_reason}" for p in prior_failures],
    )
    return actions


def esd_role(state: MoleculeState) -> Optional[str]:
    """``"S1"`` / ``"T1"`` for an ESD state, else None."""
    return state_metadata(state).get("esd_role")


_TS_CHECK_TYPES = {TaskType.ts_confsearch: "confsearch", TaskType.ts_singlepoint: "singlepoint"}


def _check_type(session: Session, task: ComputationTask) -> str:
    """The task type whose output checks apply; an ESD S1 optimisation gets the
    excited-state ones, a densities singlepoint the cube check, and a Reactivity
    singlepoint or vertical the Reactivity block checks plus the cube check.
    A TS conformer search and singlepoint are checked as their plain types."""
    if task.task_type in _TS_CHECK_TYPES:
        return _TS_CHECK_TYPES[task.task_type]
    if task.task_type == TaskType.optimization:
        state = session.get(MoleculeState, task.state_id)
        if state is not None and esd_role(state) == "S1":
            return "optimization_excited"
        if state is not None and _is_atom_frequency(state, task):
            return ATOM_FREQUENCY
    if task.task_type.value in categories.REACTIVITY_TYPES:
        state = session.get(MoleculeState, task.state_id)
        if state is not None and _is_reactivity(state, task):
            return "singlepoint_reactivity"
    if task.task_type == TaskType.singlepoint:
        state = session.get(MoleculeState, task.state_id)
        if state is not None and _keeps_cubes(state, task):
            return "singlepoint_densities"
    return task.task_type.value


def _is_atom_frequency(state: MoleculeState, task: ComputationTask) -> bool:
    """Whether *task* is a single atom's optimisation, run as a frequency job."""
    return task.task_type == TaskType.optimization and bool(state_metadata(state).get(SINGLE_ATOM))


def _imag_freq_tolerance(session: Session, task: ComputationTask) -> Optional[float]:
    """The imaginary-mode cutoff of an optimisation's or OptTS's state; None for other tasks."""
    if task.task_type not in (TaskType.optimization, TaskType.ts_opt):
        return None
    state = session.get(MoleculeState, task.state_id)
    return results.imaginary_cutoff(state) if state is not None else None


def _electron_count_tolerance(session: Session, task: ComputationTask) -> Optional[float]:
    """How far a job's grid-integrated electron count may stray from an integer; None: unchecked."""
    state = session.get(MoleculeState, task.state_id)
    value = state_metadata(state).get("electron_count_tolerance")
    return float(value) if value is not None else None


def _keeps_cubes(state: MoleculeState, task: ComputationTask) -> bool:
    """Whether a singlepoint's density cubes feed the Densities category."""
    if task.task_type != TaskType.singlepoint:
        return False
    return bool(state_metadata(state).get(categories.DENSITIES))


def _runs_nbo(state: MoleculeState, task: ComputationTask) -> bool:
    """Whether a singlepoint runs NBO: the NBO category's relaxed one, or a Reactivity one."""
    if _is_reactivity(state, task):
        return True
    if task.task_type != TaskType.singlepoint:
        return False
    return bool(state_metadata(state).get(categories.NBO))


def _is_reactivity(state: MoleculeState, task: ComputationTask) -> bool:
    """Whether *task* is a singlepoint or vertical of a state that asks for Reactivity."""
    if task.task_type.value not in categories.REACTIVITY_TYPES:
        return False
    return bool(state_metadata(state).get(categories.REACTIVITY))


def _get_stage_config(
    settings: Settings, task_type: TaskType, state: Optional[MoleculeState] = None,
    computed: Optional[dict] = None,
):
    """Return the :class:`StageConfig` for a given task type.

    *computed* is a built rate task's record, which says whether any channel runs HT.
    """
    if task_type.value.startswith("esd_"):
        from autodft.qm.orca import esd_inputs

        if state is None or esd_inputs.is_fc(task_type.value, state_metadata(state), computed):
            return settings.pipeline.esd
        return settings.pipeline.esd_tddft
    elif task_type in (TaskType.ts_endpoints, TaskType.ts_neb):
        return settings.pipeline.ts_xtb
    elif task_type in (TaskType.ts_opt, TaskType.ts_irc):
        return settings.pipeline.optimization
    elif task_type in (TaskType.confsearch, TaskType.ts_confsearch):
        return settings.pipeline.confsearch
    elif task_type == TaskType.optimization:
        if state is not None and esd_role(state) == "S1":
            return settings.pipeline.excited_optimization
        return settings.pipeline.optimization
    elif task_type == TaskType.singlepoint_nmr and state_metadata(state).get("nmr_method") == "dh":
        return settings.pipeline.nmr_dh
    else:
        # All singlepoint variants share the singlepoint config
        return settings.pipeline.singlepoint
