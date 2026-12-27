"""Destructive maintenance (wipes, database reset) and account administration.

Every wipe is two calls: a preview that only counts, then the wipe with the
confirmation string (project name, molecule SMILES or "RESET THE DATABASE") echoed back.
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlmodel import col, func, select

from autodft import accounts
from autodft.api import admin_ops, project_jobs
from autodft.api.identity import Identity, current_identity, require_admin, require_molecule, resolve_project
from autodft.api.routes.common import confirmation_error, get_active_settings, reject_bad_project
from autodft.db import get_session
from autodft.engine import circuit_breaker, nmr_references, submission_hold
from autodft.models import Molecule, User, UserRole

logger = logging.getLogger(__name__)

router = APIRouter()


class WipeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirm: str
    # Project wipes keep <export_data>/<project>/ unless asked.
    delete_exports: bool = False


class ResetRequest(BaseModel):
    confirm: str
    delete_files: bool = True
    keep_headers: bool = True


def _admin_scheduler(settings):
    """A scheduler to cancel the wiped jobs with; None without SLURM, so a wipe still works."""
    try:
        from autodft.engine.scheduler import SlurmScheduler

        return SlurmScheduler(
            partition=settings.slurm.partition, nice=settings.slurm.nice,
        )
    except Exception:  # noqa: BLE001
        logger.exception("No scheduler available; not cancelling jobs")
        return None


@router.get("/api/wipe-status")
def api_wipe_status(identity: Identity = Depends(current_identity)):
    """Whether a destructive operation is still deleting files.

    A project wipe and a database reset answer as soon as the rows are gone
    and the directories are renamed out of the way; the unlinking continues
    on a background thread, and until it finishes another wipe is refused.
    """

    operation = admin_ops.current_operation()
    if not identity.is_admin:
        # The label names the project being wiped, which may be someone
        # else's. A user only needs to know that they have to wait.
        return {"running": operation is not None, "operation": None,
                "file_removal": None}
    return {
        "running": operation is not None,
        "operation": operation,
        "file_removal": admin_ops.removal_status(),
    }


@router.get("/api/projects/{name}/wipe-preview")
def api_project_wipe_preview(
    name: str, identity: Identity = Depends(current_identity),
):
    """What a wipe of this project would delete. Read-only."""
    bad = reject_bad_project(name)
    if bad is not None:
        return bad
    with get_session() as session:
        name = resolve_project(session, identity, name)

    settings = get_active_settings()
    with get_session() as session:
        return admin_ops.preview_project_wipe(
            session, name, settings.comp_data_path, settings.export_data_path,
        )


@router.post("/api/projects/{name}/wipe")
def api_project_wipe(
    name: str, body: WipeRequest,
    identity: Identity = Depends(current_identity),
):
    """Permanently delete a project: DB rows, raw comp_data, exported data.

    Requires ``confirm`` to equal the project name exactly. Irreversible.

    Scoped, not admin-only: a user may wipe their own projects. The name
    is resolved through :func:`resolve_project`, so someone else's answers
    404 exactly as it does for a read.
    """
    bad = reject_bad_project(name)
    if bad is not None:
        return bad
    with get_session() as session:
        name = resolve_project(session, identity, name)

    if body.confirm != name:
        return confirmation_error(name, body.confirm)

    settings = get_active_settings()
    try:
        with admin_ops.exclusive(f"wipe of project {name!r}"), project_jobs.wiping(name):
            with get_session() as session:
                return admin_ops.wipe_project(
                    session, name, settings.comp_data_path, settings.export_data_path,
                    delete_exports=body.delete_exports,
                    scheduler=_admin_scheduler(settings),
                )
    except (admin_ops.WipeInProgress, project_jobs.JobInProgress) as exc:
        return JSONResponse(status_code=409, content={"detail": str(exc)})
    except ValueError as exc:
        return JSONResponse(status_code=409, content={"detail": str(exc)})
    except Exception as exc:
        logger.exception("Wipe failed for project %r", name)
        return JSONResponse(
            status_code=500,
            content={"detail": f"Wipe failed: {type(exc).__name__}: {exc}"},
        )


@router.get("/api/molecules/{molecule_id}/wipe-preview")
def api_molecule_wipe_preview(
    molecule_id: int, identity: Identity = Depends(current_identity),
):
    """What wiping this single calculation would delete. Read-only."""

    settings = get_active_settings()
    with get_session() as session:
        require_molecule(session, identity, molecule_id)
        preview = admin_ops.preview_molecule_wipe(
            session, molecule_id, settings.comp_data_path,
        )
    if preview is None:
        return JSONResponse(status_code=404, content={"detail": f"Molecule {molecule_id} not found"})
    return preview


@router.post("/api/molecules/{molecule_id}/wipe")
def api_molecule_wipe(
    molecule_id: int, body: WipeRequest,
    identity: Identity = Depends(current_identity),
):
    """Delete one molecule with its states, tasks, jobs and raw files.

    Requires ``confirm`` to equal the molecule's SMILES exactly. A user
    may wipe their own molecules; someone else's answers 404.
    """

    settings = get_active_settings()
    try:
        with admin_ops.exclusive(f"wipe of molecule {molecule_id}"):
            with get_session() as session:
                mol = require_molecule(session, identity, molecule_id)
                if body.confirm != mol.smiles:
                    return confirmation_error(mol.smiles, body.confirm)
                project = mol.project_name
            with project_jobs.wiping(project), get_session() as session:
                return admin_ops.wipe_molecule(
                    session, molecule_id, settings.comp_data_path,
                    scheduler=_admin_scheduler(settings),
                )
    except (admin_ops.WipeInProgress, project_jobs.JobInProgress) as exc:
        return JSONResponse(status_code=409, content={"detail": str(exc)})
    except ValueError as exc:
        return JSONResponse(status_code=409, content={"detail": str(exc)})
    except Exception as exc:
        logger.exception("Wipe failed for molecule %d", molecule_id)
        return JSONResponse(
            status_code=500,
            content={"detail": f"Wipe failed: {type(exc).__name__}: {exc}"},
        )


class CreateUserRequest(BaseModel):
    username: str = Field(max_length=32)
    display_name: str = Field(default="", max_length=128)
    role: str = "user"


class ReassignRequest(BaseModel):
    owner: str = Field(max_length=32)


def _user_summary(session, user, counts: Optional[dict] = None) -> dict:
    """One account's row for the admin listing.

    *counts* is an optional ``{project_name: molecules}`` map so the
    listing can group once instead of running a COUNT per user.
    """

    projects = accounts.projects_owned_by(session, user)
    if counts is None:
        molecules = session.exec(
            select(func.count())
            .select_from(Molecule)
            .where(col(Molecule.project_name).in_([p.qualified_name for p in projects] or [""]))
        ).one()
    else:
        molecules = sum(counts.get(p.qualified_name, 0) for p in projects)
    return {
        "username": user.username,
        "display_name": user.display_name,
        "role": user.role.value,
        "active": user.active,
        "api_key_prefix": user.api_key_prefix,
        "projects": [p.name for p in projects],
        "molecules": molecules,
        "created_at": user.created_at.isoformat() if user.created_at else None,
        "last_seen_at": user.last_seen_at.isoformat() if user.last_seen_at else None,
    }


@router.get("/api/admin/users")
def api_users(identity: Identity = Depends(current_identity)):
    """Every account, with what it owns."""
    require_admin(identity)

    with get_session() as session:
        users = session.exec(select(User).order_by(col(User.username))).all()
        counts = dict(session.exec(
            select(Molecule.project_name, func.count())
            .group_by(Molecule.project_name)
        ).all())
        return [_user_summary(session, u, counts) for u in users]


@router.post("/api/admin/users")
def api_create_user(
    body: CreateUserRequest, identity: Identity = Depends(current_identity),
):
    """Create an account and mint its API key.

    The key is in the response and nowhere else: only its hash is stored,
    so it can afterwards be rotated but never read back.
    """
    require_admin(identity)
    from autodft.models import UserRole

    try:
        role = UserRole(body.role)
    except ValueError:
        return JSONResponse(
            status_code=400,
            content={"detail": f"Unknown role {body.role!r}. Use 'admin' or 'user'."},
        )

    with get_session() as session:
        try:
            user, key = accounts.create_user(
                session, body.username, display_name=body.display_name, role=role,
            )
        except (accounts.AccountError, ValueError) as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        summary = _user_summary(session, user)

    summary["api_key"] = key
    summary["api_key_warning"] = (
        "This key is shown once. Copy it now -- it cannot be recovered, "
        "only rotated."
    )
    return summary


@router.post("/api/admin/users/{username}/rotate-key")
def api_rotate_key(username: str, identity: Identity = Depends(current_identity)):
    """Issue a new key, invalidating the old one immediately."""
    require_admin(identity)

    with get_session() as session:
        user = accounts.get_user_by_username(session, username)
        if user is None:
            return JSONResponse(
                status_code=404, content={"detail": f"No user named {username!r}."},
            )
        key = accounts.rotate_api_key(session, user)
        summary = _user_summary(session, user)
    summary["api_key"] = key
    return summary


@router.post("/api/admin/users/{username}")
def api_update_user(
    username: str,
    active: Optional[bool] = Query(None),
    identity: Identity = Depends(current_identity),
):
    """Deactivate or reactivate an account.

    There is no delete: an account whose projects still hold hundreds of
    gigabytes should not disappear in one click. Wipe or reassign the
    projects first, deliberately, then deactivate.
    """
    require_admin(identity)

    with get_session() as session:
        user = accounts.get_user_by_username(session, username)
        if user is None:
            return JSONResponse(
                status_code=404, content={"detail": f"No user named {username!r}."},
            )
        if user.username == accounts.ADMIN_USERNAME and active is False:
            return JSONResponse(
                status_code=400,
                content={"detail": "The admin account cannot be deactivated."},
            )
        if active is not None:
            user.active = active
            session.add(user)
            session.commit()
            session.refresh(user)
        return _user_summary(session, user)


@router.post("/api/admin/projects/{name}/reassign")
def api_reassign_project(
    name: str, body: ReassignRequest,
    identity: Identity = Depends(current_identity),
):
    """Move a project to another owner, with its job rows and export directory."""
    require_admin(identity)
    bad = reject_bad_project(name)
    if bad is not None:
        return bad
    from autodft.api import project_jobs

    # Lock before session, as start_job does: no job starts between the check and the move.
    with project_jobs.creation_lock(), get_session() as session:
        name = resolve_project(session, identity, name)

        if nmr_references.is_reference_project(name):
            return JSONResponse(
                status_code=409,
                content={"detail": "The NMR reference project is managed by the pipeline and cannot be reassigned."},
            )
        new_owner = accounts.get_user_by_username(session, body.owner)
        if new_owner is None:
            return JSONResponse(
                status_code=404, content={"detail": f"No user named {body.owner!r}."},
            )
        try:
            project_jobs.assert_no_active_job(session, name)
            project = accounts.reassign_project(
                session, name, new_owner, export_root=get_active_settings().export_data_path,
            )
        except (accounts.AccountError, project_jobs.JobInProgress) as exc:
            return JSONResponse(status_code=409, content={"detail": str(exc)})
        return {"project": project.qualified_name, "owner": new_owner.username}


@router.get("/api/admin/circuit-breaker")
def api_circuit_breaker_status():
    """Each owner's failure breaker: the tripped ones and those with recent failures."""

    settings = get_active_settings()
    window = settings.pipeline.failure_breaker_window
    tripped = circuit_breaker.tripped_owners(settings.data_path)
    owners = []
    with get_session() as session:
        for owner in sorted(circuit_breaker.owners(session) | set(tripped)):
            ratio, failed, judged = circuit_breaker.recent_failure_ratio(
                session, window, owner, since=circuit_breaker.reset_time(settings.data_path, owner),
            )
            if failed or owner in tripped:
                owners.append({
                    "owner": owner,
                    "tripped": owner in tripped,
                    "state": tripped.get(owner),
                    "recent_failure_ratio": round(ratio, 4),
                    "recent_failed": failed,
                    "recent_judged": judged,
                })
    return {
        "tripped": bool(tripped),
        "owners": owners,
        "threshold": settings.pipeline.failure_breaker_ratio,
        "window": window,
    }


class CircuitBreakerResetRequest(BaseModel):
    owner: Optional[str] = None


@router.post("/api/admin/circuit-breaker/reset")
def api_circuit_breaker_reset(
    body: Optional[CircuitBreakerResetRequest] = None,
    identity: Identity = Depends(current_identity),
):
    """Clear one owner's breaker, or every owner's, so their jobs are created and submitted again.

    Deliberately manual: once submission stops no new tasks are judged, so
    the failure ratio cannot recover on its own. Fix the cause first. A reset
    starts the owner's failure count afresh.
    """
    require_admin(identity)

    settings = get_active_settings()
    try:
        with get_session() as session:
            cleared = circuit_breaker.reset(session, settings.data_path, body.owner if body else None)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"detail": str(exc)})
    return {"reset": cleared, "tripped": sorted(circuit_breaker.tripped_owners(settings.data_path))}


class SubmissionHoldRequest(BaseModel):
    reason: str = Field(default="", max_length=500)


@router.get("/api/admin/submission-hold")
def api_submission_hold_status(identity: Identity = Depends(current_identity)):
    """Whether an admin has paused sbatch submission."""
    require_admin(identity)

    state = submission_hold.read_state(get_active_settings().data_path)
    return {"held": state is not None, "state": state}


@router.post("/api/admin/submission-hold")
def api_submission_hold_set(
    body: SubmissionHoldRequest, identity: Identity = Depends(current_identity),
):
    """Stop submitting jobs; results are still processed and followups prepared."""
    require_admin(identity)

    state = submission_hold.hold(
        get_active_settings().data_path, identity.username, body.reason.strip(),
    )
    return {"held": True, "state": state}


@router.post("/api/admin/submission-hold/release")
def api_submission_hold_release(identity: Identity = Depends(current_identity)):
    """Resume submission on the next tick."""
    require_admin(identity)

    was_held = submission_hold.release(get_active_settings().data_path)
    return {"released": was_held, "held": False}


@router.get("/api/admin/reset-preview")
def api_reset_preview(identity: Identity = Depends(current_identity)):
    """Everything currently in the database. Read-only, and reads no files.

    Disk usage is *not* here: see ``/api/admin/disk-usage``. This endpoint
    is fetched every time the admin page renders, and measuring 32 GB
    across the network mount took five minutes per render.
    """
    require_admin(identity)

    with get_session() as session:
        return admin_ops.preview_database_reset(session)


@router.get("/api/admin/disk-usage")
def api_disk_usage(identity: Identity = Depends(current_identity)):
    """The last measurement, without starting one. ``null`` if never asked."""
    require_admin(identity)

    return {"usage": admin_ops.disk_usage_status()}


@router.post("/api/admin/disk-usage")
def api_disk_usage_measure(identity: Identity = Depends(current_identity)):
    """Start measuring the data directory, and report progress.

    Answers immediately: the walk runs on its own thread and the caller
    polls the GET above. A request arriving while a walk is under way joins
    it rather than starting a second stat storm on the same mount.
    """
    require_admin(identity)

    settings = get_active_settings()
    return {"usage": admin_ops.start_disk_usage(
        settings.comp_data_path, settings.export_data_path,
    )}


@router.post("/api/admin/reset-database")
def api_reset_database(
    body: ResetRequest, identity: Identity = Depends(current_identity),
):
    """Empty every pipeline table, and by default every data directory.

    Requires ``confirm`` to equal ``RESET THE DATABASE`` exactly. Saved
    headers are kept unless ``keep_headers`` is false, in which case the
    standard set is reseeded.
    """
    require_admin(identity)

    if body.confirm != admin_ops.RESET_CONFIRMATION:
        return confirmation_error(admin_ops.RESET_CONFIRMATION, body.confirm)

    settings = get_active_settings()
    try:
        # A reset empties every project: refused while any has an archive/export running.
        with admin_ops.exclusive("database reset"), project_jobs.wiping(None):
            with get_session() as session:
                return admin_ops.reset_database(
                    session, settings.comp_data_path, settings.export_data_path,
                    data_path=settings.data_path, delete_files=body.delete_files, keep_headers=body.keep_headers,
                    scheduler=_admin_scheduler(settings),
                )
    except (admin_ops.WipeInProgress, project_jobs.JobInProgress, ValueError) as exc:
        return JSONResponse(status_code=409, content={"detail": str(exc)})
    except Exception as exc:
        logger.exception("Database reset failed")
        return JSONResponse(
            status_code=500,
            content={"detail": f"Reset failed: {type(exc).__name__}: {exc}"},
        )
