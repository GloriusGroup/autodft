"""Read-only pipeline views: overview, molecules, tasks, jobs, queue and cluster health."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query, Response

from autodft import service
from autodft.api.identity import Identity
from autodft.api.routes.common import current_identity

router = APIRouter()

# The job fields the molecule detail lists.
_JOB_KEYS = ("id", "attempt", "slurm_jobid", "slurm_status", "success", "fail_reason", "orca_error", "retry_actions")


@router.get("/api/overview")
def api_overview(identity: Identity = Depends(current_identity)):
    """Pipeline overview statistics, counting only the caller's work.

    Global counts here told every user exactly how much everyone else was
    running -- and, since the numbers are what the dashboard's front page
    is built from, made the whole page describe someone else's campaign.
    """
    out = service.status(identity)
    del out["cluster"]
    return out


@router.get("/api/molecules")
def api_molecules(
    project: Optional[str] = Query(None),
    limit: int = Query(20, ge=1, le=200),
    offset: int = Query(0, ge=0),
    identity: Identity = Depends(current_identity),
):
    """List molecules with optional project filter."""
    return service.search(identity, "molecules", project=project, limit=limit, offset=offset)["items"]


@router.get("/api/molecules/{molecule_id}")
def api_molecule_detail(molecule_id: int, identity: Identity = Depends(current_identity)):
    """Single molecule detail with all states, tasks, and jobs."""
    found = service.status(identity, molecule_id=molecule_id)
    mol = found["molecule"]
    return {
        "id": mol["id"],
        "smiles": mol["smiles"],
        "project_name": mol["project"],
        "created_at": mol["created_at"],
        "states": [{
            "id": state["id"],
            "description": state["label"],
            "multiplicity": state["multiplicity"],
            "charge": state["charge"],
            "tasks": [{
                "id": task["id"],
                "task_type": task["type"],
                "status": task["status"],
                "created_at": task["created_at"],
                "jobs": [{key: job[key] for key in _JOB_KEYS} for job in task["jobs"]],
                **({"connectivity": task["connectivity"]} if task["connectivity"] is not None else {}),
            } for task in found["tasks"] if task["state_id"] == state["id"]],
        } for state in mol["states"]],
    }


@router.get("/api/tasks")
def api_tasks(
    status: Optional[str] = Query(None),
    type: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=500),
    identity: Identity = Depends(current_identity),
):
    """List tasks with optional status and type filters."""
    return service.search(identity, "tasks", status=status, type=type, limit=limit)["items"]


@router.get("/api/jobs")
def api_jobs(
    response: Response,
    status: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=500),
    identity: Identity = Depends(current_identity),
):
    """Newest jobs of a SLURM state or a SLURM_STATUS_GROUPS name; X-Total-Count counts all matches."""
    found = service.search(identity, "jobs", status=status, limit=limit)
    response.headers["X-Total-Count"] = str(found["total"])
    return found["items"]


@router.get("/api/queue")
def api_queue(identity: Identity = Depends(current_identity)):
    """Show the entrypoint queue (unstarted entries)."""
    return service.search(identity, "queue", limit=None)["items"]


@router.get("/api/entrypoints/failed")
def api_failed_entrypoints(identity: Identity = Depends(current_identity)):
    """Entrypoints that hit a processing error and were never expanded
    into molecules/tasks (e.g. unparseable SMILES). Surface these so the
    user can fix the input and resubmit.

    Filtered to the caller: a failed entrypoint carries the SMILES that was
    submitted, so an unfiltered list handed every user everyone else's
    structures.
    """
    return service.search(identity, "failed_submissions", limit=None)["items"]


@router.get("/api/cluster")
def api_cluster_status(identity: Identity = Depends(current_identity)):
    """Read-only pipeline health for scripts (the dashboard does not call it): breaker, hold and queue depth.

    The breaker flag is the caller's own or, for admin, any owner's.
    """
    return service.status(identity)["cluster"]
