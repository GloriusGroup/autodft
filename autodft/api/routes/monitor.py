"""Read-only pipeline views: overview, molecules, tasks, jobs, queue and cluster health."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query, Response
from fastapi.responses import JSONResponse
from sqlmodel import col, func, select

from autodft.api.identity import (
    Identity,
    current_identity,
    require_molecule,
    resolve_project,
    scope_jobs,
    scope_molecules,
    scope_tasks,
    visible_entrypoints,
)
from autodft.api.routes.common import get_active_settings
from autodft.db import get_session
from autodft.engine import circuit_breaker, submission_hold
from autodft.extraction import results as stored
from autodft.models import (
    CalculationEntrypoint,
    ComputationJob,
    ComputationTask,
    Molecule,
    MoleculeState,
    TaskStatus,
    TaskType,
)
from autodft.models.enums import SLURM_STATUS_GROUPS

router = APIRouter()


@router.get("/api/overview")
def api_overview(identity: Identity = Depends(current_identity)):
    """Pipeline overview statistics, counting only the caller's work.

    Global counts here told every user exactly how much everyone else was
    running -- and, since the numbers are what the dashboard's front page
    is built from, made the whole page describe someone else's campaign.
    """
    with get_session() as session:
        molecule_count = session.exec(
            scope_molecules(
                select(func.count()).select_from(Molecule), session, identity,
            )
        ).one()

        task_counts = {}
        for status in TaskStatus:
            count = session.exec(
                scope_tasks(
                    select(func.count())
                    .select_from(ComputationTask)
                    .where(ComputationTask.status == status),
                    session, identity,
                )
            ).one()
            task_counts[status.value] = count

        job_counts: dict[str, int] = {}
        rows = session.exec(
            scope_jobs(
                select(ComputationJob.slurm_status, func.count())
                .select_from(ComputationJob),
                session, identity,
            ).group_by(ComputationJob.slurm_status)
        ).all()
        for slurm_status, count in rows:
            job_counts[slurm_status or "unknown"] = count
        job_groups = {
            group: sum(job_counts.get(state, 0) for state in states)
            for group, states in SLURM_STATUS_GROUPS.items()
        }

        queued = session.exec(
            select(CalculationEntrypoint)
            .where(col(CalculationEntrypoint.time_started).is_(None))
        ).all()
        queue_length = len(visible_entrypoints(queued, session, identity))

    return {
        "molecules": molecule_count,
        "tasks": task_counts,
        "jobs": job_counts,
        "job_groups": job_groups,
        "queue_length": queue_length,
    }


@router.get("/api/molecules")
def api_molecules(
    project: Optional[str] = Query(None),
    limit: int = Query(20, ge=1, le=200),
    offset: int = Query(0, ge=0),
    identity: Identity = Depends(current_identity),
):
    """List molecules with optional project filter."""
    with get_session() as session:
        stmt = select(Molecule).order_by(col(Molecule.created_at).desc())
        if project:
            stmt = stmt.where(
                Molecule.project_name == resolve_project(session, identity, project)
            )
        stmt = scope_molecules(stmt, session, identity)
        stmt = stmt.offset(offset).limit(limit)
        molecules = session.exec(stmt).all()

        results = []
        for mol in molecules:
            state_count = session.exec(
                select(func.count())
                .select_from(MoleculeState)
                .where(MoleculeState.molecule_id == mol.id)
            ).one()
            results.append(
                {
                    "id": mol.id,
                    "smiles": mol.smiles,
                    "project_name": mol.project_name,
                    "created_at": mol.created_at.isoformat() if mol.created_at else None,
                    "state_count": state_count,
                }
            )
    return results


@router.get("/api/molecules/{molecule_id}")
def api_molecule_detail(
    molecule_id: int, identity: Identity = Depends(current_identity),
):
    """Single molecule detail with all states, tasks, and jobs."""
    with get_session() as session:
        mol = require_molecule(session, identity, molecule_id)
        if mol is None:
            return JSONResponse(status_code=404, content={"detail": "Molecule not found"})

        checks = stored.connectivity_by_task(
            session, [t.id for s in mol.states for t in s.tasks if t.task_type == TaskType.optimization],
        )
        states_data = []
        for state in mol.states:
            tasks_data = []
            for task in state.tasks:
                jobs_data = [
                    {
                        "id": job.id,
                        "attempt": job.attempt,
                        "slurm_jobid": job.slurm_jobid,
                        "slurm_status": job.slurm_status,
                        "success": job.success,
                        "fail_reason": job.fail_reason,
                    }
                    for job in task.jobs
                ]
                tasks_data.append(
                    {
                        "id": task.id,
                        "task_type": task.task_type.value,
                        "status": task.status.value,
                        "created_at": task.created_at.isoformat() if task.created_at else None,
                        "jobs": jobs_data,
                        **({"connectivity": checks[task.id]} if task.id in checks else {}),
                    }
                )
            states_data.append(
                {
                    "id": state.id,
                    "description": state.description,
                    "multiplicity": state.multiplicity,
                    "charge": state.charge,
                    "tasks": tasks_data,
                }
            )

        return {
            "id": mol.id,
            "smiles": mol.smiles,
            "project_name": mol.project_name,
            "created_at": mol.created_at.isoformat() if mol.created_at else None,
            "states": states_data,
        }


@router.get("/api/tasks")
def api_tasks(
    status: Optional[str] = Query(None),
    type: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=500),
    identity: Identity = Depends(current_identity),
):
    """List tasks with optional status and type filters."""
    for name, value, enum in (("status", status, TaskStatus), ("type", type, TaskType)):
        if value and value not in {e.value for e in enum}:
            return JSONResponse(status_code=400, content={
                "detail": f"{name} must be one of: {', '.join(e.value for e in enum)}."})
    with get_session() as session:
        stmt = select(ComputationTask).order_by(
            col(ComputationTask.updated_at).desc()
        )
        stmt = scope_tasks(stmt, session, identity)
        if status:
            stmt = stmt.where(ComputationTask.status == TaskStatus(status))
        if type:
            stmt = stmt.where(ComputationTask.task_type == TaskType(type))
        stmt = stmt.limit(limit)
        tasks = session.exec(stmt).all()

        results = []
        for task in tasks:
            # Fetch the molecule SMILES through state relationship
            smiles = None
            if task.state and task.state.molecule:
                smiles = task.state.molecule.smiles

            results.append(
                {
                    "id": task.id,
                    "task_type": task.task_type.value,
                    "status": task.status.value,
                    "state_id": task.state_id,
                    "smiles": smiles,
                    "created_at": task.created_at.isoformat() if task.created_at else None,
                    "updated_at": task.updated_at.isoformat() if task.updated_at else None,
                }
            )
    return results


@router.get("/api/jobs")
def api_jobs(
    response: Response,
    status: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=500),
    identity: Identity = Depends(current_identity),
):
    """Newest jobs of a SLURM state or a SLURM_STATUS_GROUPS name; X-Total-Count counts all matches."""
    with get_session() as session:
        stmt = scope_jobs(select(ComputationJob), session, identity)
        counted = scope_jobs(select(func.count()).select_from(ComputationJob), session, identity)
        if status:
            match = col(ComputationJob.slurm_status).in_(SLURM_STATUS_GROUPS.get(status, {status}))
            stmt = stmt.where(match)
            counted = counted.where(match)
        jobs = session.exec(stmt.order_by(col(ComputationJob.id).desc()).limit(limit)).all()
        total = session.exec(counted).one()

        results = []
        for job in jobs:
            results.append(
                {
                    "id": job.id,
                    "task_id": job.task_id,
                    "attempt": job.attempt,
                    "slurm_jobid": job.slurm_jobid,
                    "slurm_status": job.slurm_status,
                    "success": job.success,
                    "fail_reason": job.fail_reason,
                    "time_start": job.time_start.isoformat() if job.time_start else None,
                    "time_end": job.time_end.isoformat() if job.time_end else None,
                }
            )
    response.headers["X-Total-Count"] = str(total)
    return results


@router.get("/api/queue")
def api_queue(identity: Identity = Depends(current_identity)):
    """Show the entrypoint queue (unstarted entries)."""
    with get_session() as session:
        stmt = (
            select(CalculationEntrypoint)
            .where(col(CalculationEntrypoint.time_started).is_(None))
            .order_by(CalculationEntrypoint.priority.desc(), CalculationEntrypoint.time_created)  # type: ignore[union-attr]
        )
        entries = visible_entrypoints(session.exec(stmt).all(), session, identity)

        results = []
        for entry in entries:
            results.append(
                {
                    "id": entry.id,
                    "smiles": entry.smiles,
                    "priority": entry.priority,
                    "time_created": entry.time_created.isoformat() if entry.time_created else None,
                    "processing_error": entry.processing_error,
                }
            )
    return results


@router.get("/api/entrypoints/failed")
def api_failed_entrypoints(identity: Identity = Depends(current_identity)):
    """Entrypoints that hit a processing error and were never expanded
    into molecules/tasks (e.g. unparseable SMILES). Surface these so the
    user can fix the input and resubmit.

    Filtered to the caller: a failed entrypoint carries the SMILES that was
    submitted, so an unfiltered list handed every user everyone else's
    structures.
    """
    with get_session() as session:
        stmt = (
            select(CalculationEntrypoint)
            .where(col(CalculationEntrypoint.processing_error).is_not(None))
            .order_by(col(CalculationEntrypoint.time_started).desc())
        )
        entries = visible_entrypoints(session.exec(stmt).all(), session, identity)
        return [
            {
                "id": e.id,
                "smiles": e.smiles,
                "priority": e.priority,
                "time_created": e.time_created.isoformat() if e.time_created else None,
                "time_started": e.time_started.isoformat() if e.time_started else None,
                "processing_error": e.processing_error,
            }
            for e in entries
        ]


@router.get("/api/cluster")
def api_cluster_status(identity: Identity = Depends(current_identity)):
    """Read-only pipeline health, for everyone who is signed in.

    Without this a user cannot tell "my jobs are stuck" from "the pipeline
    is halted" without asking an administrator. It exposes no one else's
    data: a queue depth and a breaker flag, the caller's own or, for admin, any owner's.
    """

    settings = get_active_settings()
    if identity.is_admin:
        tripped = bool(circuit_breaker.tripped_owners(settings.data_path))
    else:
        tripped = circuit_breaker.read_state(settings.data_path, identity.username) is not None
    held = submission_hold.read_state(settings.data_path)
    with get_session() as session:
        waiting = session.exec(
            select(func.count())
            .select_from(CalculationEntrypoint)
            .where(col(CalculationEntrypoint.time_started).is_(None))
        ).one()
    return {
        "breaker_tripped": tripped,
        "submissions_held": held is not None,
        "queued_entrypoints": waiting,
    }
