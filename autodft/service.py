"""The library surface every interface calls; the read verbs status, search and results.

Each verb takes the caller's Identity, opens its own session, returns JSON-serialisable data
and raises refusals (autodft.refusals.Refused); only ``results(view="file")`` may also raise
``densities.CubeError``, a fault (500), when orca_plot cannot build a cube.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Literal, Optional

from sqlmodel import col, func, select

from autodft import accounts, paths, schemas
from autodft.analysis import densities, spectroscopy
from autodft.analysis.methods import project_methods
from autodft.analysis.state_analysis import analyze_project
from autodft.api import admin_ops, project_jobs
from autodft.api.identity import (
    Identity, require_molecule, resolve_project, scope_jobs, scope_molecules, scope_tasks, visible_entrypoints,
    visible_projects,
)
from autodft.config import get_active_settings
from autodft.db import get_session
from autodft.engine import circuit_breaker, submission_hold
from autodft.extraction import results as stored
from autodft.extraction.extractor import _TREE_STEMS
from autodft.models import (
    CalculationEntrypoint, ComputationJob, ComputationTask, JobResult, Molecule, MoleculeState, TaskStatus, TaskType,
)
from autodft.models.enums import SLURM_STATUS_GROUPS
from autodft.models.molecule import project_is_archived, species
from autodft.models.state import state_metadata, state_order
from autodft.models.ts_reaction import LIVE, TsReaction
from autodft.qm.orca import versions
from autodft.qm.orca.parser import failed_checks
from autodft.refusals import Refused

# The workflow markers the reconcilers write into a state's metadata (engine.photophysics.mark).
PROGRESS = ("esd_seed", "esd_done", "esd_skipped", "s0_seed", "s0_verticals")
_OPEN = (TaskStatus.created, TaskStatus.pending)
# What a task offers as a file: its output, an optimisation also its final geometry.
_TASK_FILES = {"out": "output.out", "xyz": "input.xyz"}


def project_name(caller: Identity, name: str) -> str:
    """*name* (``owner/project``, ``owner:project`` or bare) as the qualified project *caller* may use."""
    paths.validate_qualified_project_name(name)
    with get_session() as session:
        return resolve_project(session, caller, name)


# ======================================================================
# status
# ======================================================================


def status(caller: Identity, *, project: Optional[str] = None, molecule_id: Optional[int] = None,
           view: Literal["summary", "molecules"] = "summary") -> dict:
    """No target: overview with ``cluster``. project: its detail, or per-conformer task status (view="molecules").
    molecule_id: ``{"molecule": Molecule, "tasks": [Task]}``."""
    if view not in ("summary", "molecules"):
        raise Refused("view must be one of: summary, molecules.")
    if molecule_id is not None and (project is not None or view != "summary"):
        raise Refused("molecule_id takes no project or view.")
    if project is None and view != "summary":
        raise Refused(f"view={view!r} needs a project.")
    if molecule_id is not None:
        return _molecule(caller, molecule_id)
    if project is None:
        return _overview(caller)
    name = project_name(caller, project)
    return _conformer_status(name) if view == "molecules" else _project(name)


def _overview(caller: Identity) -> dict:
    """Counts of the caller's work; ``cluster`` = breaker (own, or any for admin), hold and the whole queue."""
    with get_session() as session:
        molecules = session.exec(scope_molecules(
            select(func.count()).select_from(Molecule).where(species()), session, caller)).one()
        tasks = dict(session.exec(scope_tasks(
            select(ComputationTask.status, func.count()).select_from(ComputationTask), session, caller,
        ).group_by(ComputationTask.status)).all())
        jobs = {status or "unknown": count for status, count in session.exec(scope_jobs(
            select(ComputationJob.slurm_status, func.count()).select_from(ComputationJob), session, caller,
        ).group_by(ComputationJob.slurm_status)).all()}
        queued = session.exec(select(CalculationEntrypoint)
                              .where(col(CalculationEntrypoint.time_started).is_(None))).all()
        queue_length = len(visible_entrypoints(queued, session, caller))
    data_path = get_active_settings().data_path
    if caller.is_admin:
        tripped = bool(circuit_breaker.tripped_owners(data_path))
    else:
        tripped = circuit_breaker.read_state(data_path, caller.username) is not None
    return {
        "molecules": molecules,
        "tasks": {s.value: tasks.get(s, 0) for s in TaskStatus},
        "jobs": jobs,
        "job_groups": {group: sum(jobs.get(s, 0) for s in states) for group, states in SLURM_STATUS_GROUPS.items()},
        "queue_length": queue_length,
        "cluster": {"breaker_tripped": tripped,
                    "submissions_held": submission_hold.read_state(data_path) is not None,
                    "queued_entrypoints": len(queued)},
    }


def _project(name: str) -> dict:
    """Molecules with their task counts, submission progress, success rate and, with any, the TS reactions."""
    with get_session() as session:
        mols = session.exec(select(Molecule).where(Molecule.project_name == name, species())
                            .order_by(col(Molecule.created_at).desc())).all()
        mol_ids = [m.id for m in mols]
        # Two grouped queries, not five COUNTs per molecule (9.1 s at 3000 molecules).
        states = dict(session.exec(
            select(MoleculeState.molecule_id, func.count()).where(col(MoleculeState.molecule_id).in_(mol_ids))
            .group_by(col(MoleculeState.molecule_id))).all())
        by_mol: dict[int, dict[str, int]] = {}
        for molecule_id, task_status, count in session.exec(
            select(MoleculeState.molecule_id, ComputationTask.status, func.count())
            .select_from(ComputationTask)
            .join(MoleculeState, ComputationTask.state_id == MoleculeState.id)
            .where(col(MoleculeState.molecule_id).in_(mol_ids))
            .group_by(col(MoleculeState.molecule_id), col(ComputationTask.status))
        ).all():
            by_mol.setdefault(molecule_id, {})[TaskStatus(task_status).value] = count
        # Entrypoints have no project column: matched on their metadata.
        entries = [started for metadata, started in session.exec(
            select(CalculationEntrypoint.request_metadata, CalculationEntrypoint.time_started)).all()
            if accounts.metadata_project(metadata) == name]
        archived = bool(mols) and bool(project_is_archived(session, name))
        reactions = _reactions(session, name)

    rows = []
    for m in mols:
        counts = by_mol.get(m.id, {})
        n_tasks, in_flight = sum(counts.values()), sum(counts.get(s.value, 0) for s in _OPEN)
        rows.append({
            "id": m.id, "smiles": m.smiles, "states": states.get(m.id, 0), "tasks": n_tasks,
            "successful": counts.get(TaskStatus.successful.value, 0), "failed": counts.get(TaskStatus.failed.value, 0),
            "in_flight": in_flight, "done": in_flight == 0 and n_tasks > 0,
            "created_at": _iso(m.created_at),
        })
    # Done = every task terminal, successful or failed.
    in_flight_molecules = sum(1 for m in rows if not m["done"])
    if not rows:
        label = "empty"
    elif in_flight_molecules:
        label = "running"
    else:
        label = "complete_with_failures" if any(m["failed"] for m in rows) else "complete"
    out = {
        "name": name,
        "status": label,
        "archived": archived,
        "protected": admin_ops.is_protected(name),
        "in_flight_molecules": in_flight_molecules,
        "in_flight_tasks": sum(m["in_flight"] for m in rows),
        "completed_molecules": len(rows) - in_flight_molecules,
        "total_molecules": len(rows),
        "submission_progress": {"total": len(entries), "started": sum(s is not None for s in entries)},
        # Successful: has tasks, and all of them succeeded.
        "success_rate": {"total_molecules": len(rows),
                         "successful_molecules": sum(set(by_mol.get(m.id, {})) == {"successful"} for m in mols)},
        "molecules": rows,
    }
    if reactions is None:
        return out
    # Reactions fold into the status: a live one keeps the project running, a failed one marks failures.
    out["transition_states"] = reactions
    out["in_flight_tasks"] += reactions["in_flight_tasks"]
    if reactions["in_flight"]:
        out["status"] = "running"
    elif reactions["failed"] and label == "complete":
        out["status"] = "complete_with_failures"
    return out


def _reactions(session, name: str) -> Optional[dict]:
    """Counts of the project's TS reactions, or None without any; a live reaction with an archived host is archived."""
    rows = session.exec(
        select(TsReaction.status, Molecule.archived, Molecule.id)
        .join(Molecule, col(TsReaction.host_molecule_id) == Molecule.id)
        .where(TsReaction.project_name == name)
    ).all()
    if not rows:
        return None
    live = [host_id for status, archived, host_id in rows if status in LIVE and not archived]
    open_tasks = session.exec(
        select(func.count()).select_from(ComputationTask)
        .join(MoleculeState, ComputationTask.state_id == MoleculeState.id)
        .where(col(MoleculeState.molecule_id).in_(live), col(ComputationTask.status).in_(_OPEN))
    ).one() if live else 0
    return {
        "total": len(rows),
        "in_flight": len(live),
        "in_flight_tasks": open_tasks,
        "successful": sum(1 for status, _, _ in rows if status == "successful"),
        "failed": sum(1 for status, _, _ in rows if status == "failed"),
        "archived": sum(1 for status, archived, _ in rows if status in LIVE and archived),
    }


def _conformer_status(name: str) -> dict:
    """Each molecule's states and, per conformer (= optimisation), the status of every task type hanging off it.

    A slot is "successful" | "failed" | "pending" | "created" | None (not requested).
    """
    with get_session() as session:
        mols = session.exec(select(Molecule).where(Molecule.project_name == name, species())
                            .order_by(col(Molecule.id).asc())).all()
        states = session.exec(select(MoleculeState)
                              .where(col(MoleculeState.molecule_id).in_([m.id for m in mols]))).all()
        tasks = session.exec(select(ComputationTask)
                             .where(col(ComputationTask.state_id).in_([s.id for s in states]))).all()
        checks = stored.connectivity_by_task(
            session, [t.id for t in tasks if t.task_type == TaskType.optimization])

    states_by_mol: dict[int, list[MoleculeState]] = {}
    for s in states:
        states_by_mol.setdefault(s.molecule_id, []).append(s)
    tasks_by_state: dict[int, list[ComputationTask]] = {}
    deps_by_parent: dict[int, list[ComputationTask]] = {}
    for t in tasks:
        tasks_by_state.setdefault(t.state_id, []).append(t)
        if t.depends_on_task_id is not None:
            deps_by_parent.setdefault(t.depends_on_task_id, []).append(t)

    out_mols = []
    for m in mols:
        out_states = []
        for st in sorted(states_by_mol.get(m.id, []), key=state_order):
            opt_tasks = sorted((t for t in tasks_by_state.get(st.id, []) if t.task_type == TaskType.optimization),
                               key=lambda t: t.id)
            # Only successful optimisations are numbered, as in the exports.
            numbers = stored.conformer_numbers(opt_tasks)
            conformers = []
            for opt in opt_tasks:
                deps = {d.task_type: d for d in deps_by_parent.get(opt.id, [])}
                conformers.append({
                    "index": numbers.get(opt.id),
                    "optimization": opt.status.value,
                    **{t.value: _status_of(deps.get(t)) for t in (
                        TaskType.singlepoint, TaskType.singlepoint_vert_ox, TaskType.singlepoint_vert_red,
                        TaskType.singlepoint_vert_spin_change, TaskType.singlepoint_uvvis, TaskType.singlepoint_nmr)},
                    # Every task, not one per type: an HT rate runs as several parts.
                    "esd": _combined_status([
                        d for d in deps_by_parent.get(opt.id, [])
                        if d.task_type == TaskType.singlepoint_soc or d.task_type.value.startswith("esd_")
                    ]),
                    # Only optimisations judged since the bond check existed carry one.
                    **({"connectivity": checks[opt.id]} if opt.id in checks else {}),
                    # Task ids, for the downloads and the lazily fetched energies and densities.
                    "tasks": {
                        TaskType.optimization.value: opt.id,
                        **{t.value: d.id for t, d in deps.items() if t in densities.SP_TYPES},
                    },
                })
            cs = next((t for t in tasks_by_state.get(st.id, []) if t.task_type == TaskType.confsearch), None)
            out_states.append({
                "id": st.id, "description": st.description, "charge": st.charge, "multiplicity": st.multiplicity,
                "confsearch": _status_of(cs), "conformers": conformers,
            })
        out_mols.append({"id": m.id, "smiles": m.smiles, "created_at": _iso(m.created_at), "states": out_states})
    return {"name": name, "molecules": out_mols}


def _status_of(task: Optional[ComputationTask]) -> Optional[str]:
    return task.status.value if task is not None else None


def _combined_status(tasks: list[ComputationTask]) -> Optional[str]:
    """One status for several tasks: failed, else pending, else created, else successful."""
    if not tasks:
        return None
    statuses = {t.status for t in tasks}
    for s in (TaskStatus.failed, TaskStatus.pending, TaskStatus.created):
        if s in statuses:
            return s.value
    return TaskStatus.successful.value


def _molecule(caller: Identity, molecule_id: int) -> dict:
    with get_session() as session:
        row = require_molecule(session, caller, molecule_id)
        states = session.exec(select(MoleculeState).where(MoleculeState.molecule_id == row.id)
                              .order_by(col(MoleculeState.id))).all()
        tasks = session.exec(select(ComputationTask).where(col(ComputationTask.state_id).in_([s.id for s in states]))
                             .order_by(col(ComputationTask.id))).all()
        checks = stored.connectivity_by_task(session, [t.id for t in tasks if t.task_type == TaskType.optimization])
        molecule = molecule_view(row, states, tasks)
        tasks = [task_view(session, t, row.id, checks.get(t.id)) for t in tasks]
    return {"molecule": molecule.model_dump(mode="json"), "tasks": [t.model_dump(mode="json") for t in tasks]}


def molecule_view(row: Molecule, states: list[MoleculeState], tasks: list[ComputationTask]) -> schemas.Molecule:
    """*row* with its *states*, each counting its share of *tasks* by status."""
    out = []
    for st in states:
        meta = state_metadata(st)
        mine = [t.status for t in tasks if t.state_id == st.id]
        out.append({
            "id": st.id, "label": st.description, "charge": st.charge, "multiplicity": st.multiplicity,
            "method": {"header_ids": dict(zip(("confsearch", "optimization", "singlepoint"), stored.method_family(st))),
                       "advanced": meta.get("advanced"), "orca_version": versions.of(meta)},
            "request": {k: v for k, v in meta.items() if k not in PROGRESS + ("advanced", "orca_version")},
            "progress": {k: meta[k] for k in PROGRESS if k in meta},
            "counts": {s.value: mine.count(s) for s in TaskStatus},
        })
    return schemas.Molecule(id=row.id, smiles=row.smiles, project=row.project_name, kind=row.kind or "species",
                            archived=row.archived, priority=row.priority, created_at=row.created_at, states=out)


def task_view(session, task: ComputationTask, molecule_id: int, connectivity: Optional[dict] = None) -> schemas.Task:
    jobs = session.exec(select(ComputationJob).where(ComputationJob.task_id == task.id)
                        .order_by(col(ComputationJob.id))).all()
    return schemas.Task(
        id=task.id, molecule_id=molecule_id, state_id=task.state_id, type=task.task_type, status=task.status,
        depends_on=task.depends_on_task_id, input_geometry_id=task.input_geometry_id,
        output_geometry_id=task.output_geometry_id, created_at=task.created_at, connectivity=connectivity,
        jobs=[{"id": j.id, "attempt": j.attempt, "slurm_jobid": j.slurm_jobid, "slurm_status": j.slurm_status,
               "success": j.success, "failed_checks": sorted(failed_checks(j.fail_reason)),
               "fail_reason": j.fail_reason, "orca_version": j.orca_version, "path": j.job_path,
               "started": j.time_start, "ended": j.time_end, "counts": j.attempt > (task.retry_base or 0)}
              for j in jobs])


# ======================================================================
# search
# ======================================================================

SearchKind = Literal["projects", "molecules", "tasks", "jobs", "queue", "failed_submissions", "operations"]


def search(caller: Identity, kind: SearchKind, *, project: Optional[str] = None, status: Optional[str] = None,
           type: Optional[str] = None, limit: Optional[int] = 50, offset: int = 0) -> dict:
    """``{"items": [...], "total": int}``, newest first but projects (by name) and the queue (by priority);
    *total* counts every match, *limit* None lists them all. operations need *project*."""
    if kind not in _SEARCHES:
        raise Refused(f"kind must be one of: {', '.join(_SEARCHES)}.")
    if (limit is not None and limit < 1) or offset < 0:
        raise Refused("limit must be at least 1 (or None for all) and offset at least 0.")
    extra = {k for k, v in (("project", project), ("status", status), ("type", type)) if v} - _FILTERS[kind]
    if extra:
        raise Refused(f"{kind} takes no {', '.join(sorted(extra))} filter.")
    name = project_name(caller, project) if project else None
    with get_session() as session:
        items, total = _SEARCHES[kind](session, caller, name, status, type, limit, offset)
    return {"items": items, "total": total}


def _page(items: list, limit: Optional[int], offset: int) -> tuple[list, int]:
    return items[offset:offset + limit if limit is not None else None], len(items)


def _sql_page(session, stmt, counted, limit: Optional[int], offset: int) -> tuple[list, int]:
    return session.exec(stmt.offset(offset).limit(limit)).all(), session.exec(counted).one()


def _iso(value) -> Optional[str]:
    return value.isoformat() if value else None


def _projects(session, caller, name, status, type, limit, offset):
    names = session.exec(select(Molecule.project_name).distinct()).all()
    allowed = visible_projects(session, caller)
    if allowed is not None:
        names = set(names) & set(allowed)
    molecules = dict(session.exec(
        select(Molecule.project_name, func.count()).where(species()).group_by(Molecule.project_name)).all())
    # Archived as project_is_archived reads it: every molecule, reaction hosts included.
    unarchived = set(session.exec(
        select(Molecule.project_name).where(col(Molecule.archived).is_not(True)).distinct()).all())
    tasks: dict[str, dict] = {}
    for qualified, task_status, count in session.exec(
        select(Molecule.project_name, ComputationTask.status, func.count())
        .select_from(ComputationTask)
        .join(MoleculeState, ComputationTask.state_id == MoleculeState.id)
        .join(Molecule, MoleculeState.molecule_id == Molecule.id)
        .group_by(Molecule.project_name, ComputationTask.status)
    ).all():
        tasks.setdefault(qualified, {})[task_status] = count
    return _page([{
        "name": n,
        "molecules": molecules.get(n, 0),
        "tasks_total": sum(tasks.get(n, {}).values()),
        "tasks_failed": tasks.get(n, {}).get(TaskStatus.failed, 0),
        "tasks_successful": tasks.get(n, {}).get(TaskStatus.successful, 0),
        "archived": n not in unarchived and molecules.get(n, 0) > 0,
        "protected": admin_ops.is_protected(n),
    } for n in sorted(names)], limit, offset)


def _molecules(session, caller, name, status, type, limit, offset):
    where = [species(), *([Molecule.project_name == name] if name else [])]
    mols, total = _sql_page(
        session,
        scope_molecules(select(Molecule).where(*where).order_by(col(Molecule.created_at).desc()), session, caller),
        scope_molecules(select(func.count()).select_from(Molecule).where(*where), session, caller), limit, offset)
    states = dict(session.exec(
        select(MoleculeState.molecule_id, func.count()).where(col(MoleculeState.molecule_id).in_([m.id for m in mols]))
        .group_by(MoleculeState.molecule_id)).all())
    return [{"id": m.id, "smiles": m.smiles, "project_name": m.project_name, "created_at": _iso(m.created_at),
             "state_count": states.get(m.id, 0)} for m in mols], total


def _task_ids(name: str):
    return (select(ComputationTask.id).join(MoleculeState, ComputationTask.state_id == MoleculeState.id)
            .join(Molecule, MoleculeState.molecule_id == Molecule.id).where(Molecule.project_name == name))


def _tasks(session, caller, name, status, type, limit, offset):
    where = []
    for field, value, enum, column in (("status", status, TaskStatus, ComputationTask.status),
                                       ("type", type, TaskType, ComputationTask.task_type)):
        if value and value not in {e.value for e in enum}:
            raise Refused(f"{field} must be one of: {', '.join(e.value for e in enum)}.")
        if value:
            where.append(column == enum(value))
    if name:
        where.append(col(ComputationTask.id).in_(_task_ids(name)))
    tasks, total = _sql_page(
        session,
        scope_tasks(select(ComputationTask), session, caller).where(*where)
        .order_by(col(ComputationTask.updated_at).desc()),
        scope_tasks(select(func.count()).select_from(ComputationTask), session, caller).where(*where), limit, offset)
    return [{
        "id": t.id, "task_type": t.task_type.value, "status": t.status.value, "state_id": t.state_id,
        "smiles": t.state.molecule.smiles if t.state and t.state.molecule else None,
        "created_at": _iso(t.created_at), "updated_at": _iso(t.updated_at),
    } for t in tasks], total


def _jobs(session, caller, name, status, type, limit, offset):
    """*status*: a SLURM state or a SLURM_STATUS_GROUPS name."""
    where = [col(ComputationJob.slurm_status).in_(SLURM_STATUS_GROUPS.get(status, {status}))] if status else []
    if name:
        where.append(col(ComputationJob.task_id).in_(_task_ids(name)))
    jobs, total = _sql_page(
        session, scope_jobs(select(ComputationJob), session, caller).where(*where).order_by(col(ComputationJob.id).desc()),
        scope_jobs(select(func.count()).select_from(ComputationJob), session, caller).where(*where), limit, offset)
    return [{
        "id": j.id, "task_id": j.task_id, "attempt": j.attempt, "slurm_jobid": j.slurm_jobid,
        "slurm_status": j.slurm_status, "success": j.success, "fail_reason": j.fail_reason,
        "time_start": _iso(j.time_start), "time_end": _iso(j.time_end),
    } for j in jobs], total


def _entries(session, caller, name, where, order):
    entries = visible_entrypoints(session.exec(select(CalculationEntrypoint).where(where).order_by(*order)).all(),
                                  session, caller)
    return [e for e in entries if not name or accounts.entry_project(e) == name]


def _queue(session, caller, name, status, type, limit, offset):
    """Unstarted entrypoints, by priority then age."""
    entries = _entries(session, caller, name, col(CalculationEntrypoint.time_started).is_(None),
                       (col(CalculationEntrypoint.priority).desc(), CalculationEntrypoint.time_created))
    return _page([{"id": e.id, "smiles": e.smiles, "priority": e.priority, "time_created": _iso(e.time_created),
                   "processing_error": e.processing_error} for e in entries], limit, offset)


def _failed_submissions(session, caller, name, status, type, limit, offset):
    """Entrypoints whose expansion failed (e.g. an unparseable SMILES); never retried."""
    entries = _entries(session, caller, name, col(CalculationEntrypoint.processing_error).is_not(None),
                       (col(CalculationEntrypoint.time_started).desc(),))
    return _page([{"id": e.id, "smiles": e.smiles, "priority": e.priority, "time_created": _iso(e.time_created),
                   "time_started": _iso(e.time_started), "processing_error": e.processing_error}
                  for e in entries], limit, offset)


def _operations(session, caller, name, status, type, limit, offset):
    """A project's background exports and archives (Operation dicts)."""
    if name is None:
        raise Refused("Operations are listed per project.")
    return _page([project_jobs.serialize(j) for j in project_jobs.list_jobs(session, name)], limit, offset)


# The filters each kind takes.
_FILTERS = {"projects": set(), "molecules": {"project"}, "tasks": {"project", "status", "type"},
            "jobs": {"project", "status"}, "queue": {"project"}, "failed_submissions": {"project"},
            "operations": {"project"}}
_SEARCHES = {"projects": _projects, "molecules": _molecules, "tasks": _tasks, "jobs": _jobs, "queue": _queue,
             "failed_submissions": _failed_submissions, "operations": _operations}


# ======================================================================
# results
# ======================================================================

# The arguments each view takes.
_RESULT_ARGS = {"conformers": {"molecule_id", "task_id"}, "energies": set(), "densities": set(),
                "state_analysis": set(), "photophysics": {"molecule_id"}, "methods": set(),
                "file": {"task_id", "file"}}
ResultView = Literal["conformers", "energies", "densities", "state_analysis", "photophysics", "methods", "file"]


def results(caller: Identity, project: str, view: ResultView, *, molecule_id: Optional[int] = None,
            task_id: Optional[int] = None,
            file: Optional[Literal["out", "xyz", "eldens", "spindens"]] = None) -> dict:
    """conformers: the Result of every successful task (of *molecule_id*/*task_id* if given); energies, densities,
    state_analysis, photophysics (of *molecule_id* if given), methods: the dashboard's payloads;
    file: ``{"path", "filename", "bytes"}`` of task *task_id*'s *file*, building a density cube first if needed;
    ``path`` is absolute on the server (an MCP tool should send the content, not the path)."""
    if view not in _RESULT_ARGS:
        raise Refused(f"view must be one of: {', '.join(_RESULT_ARGS)}.")
    extra = ({k for k, v in (("molecule_id", molecule_id), ("task_id", task_id), ("file", file)) if v is not None}
             - _RESULT_ARGS[view])
    if extra:
        raise Refused(f"view {view!r} takes no {', '.join(sorted(extra))}.")
    name = project_name(caller, project)
    settings = get_active_settings()
    if view == "conformers":
        return {"name": name, "results": _results(name, molecule_id, task_id)}
    if view == "energies":
        return _energies(name)
    if view == "densities":
        return _densities(name)
    if view == "state_analysis":
        return analyze_project(name, settings=settings)
    if view == "photophysics":
        return spectroscopy.analyze_spectra(name, molecule_id=molecule_id, settings=settings)
    if view == "methods":
        with get_session() as session:
            return project_methods(session, settings, name)
    if view == "file" and task_id is not None and file in densities.KINDS:
        return _cube(name, task_id, file)
    if view == "file" and task_id is not None and file in _TASK_FILES:
        return _task_file(name, task_id, file)
    raise Refused(f"No results view {view!r} with file={file!r} and task_id={task_id!r}.")


def _project_tasks(session, name: str, task_types, *extra):
    """``(id, task_type, state_id, depends_on_task_id)`` of one project's successful tasks of *task_types*."""
    return session.exec(
        select(ComputationTask.id, ComputationTask.task_type, ComputationTask.state_id,
               ComputationTask.depends_on_task_id)
        .join(MoleculeState, ComputationTask.state_id == MoleculeState.id)
        .join(Molecule, MoleculeState.molecule_id == Molecule.id)
        .where(Molecule.project_name == name, species(), ComputationTask.status == TaskStatus.successful,
               col(ComputationTask.task_type).in_(list(task_types)), *extra)
    ).all()


def _results(name: str, molecule_id: Optional[int], task_id: Optional[int]) -> list[dict]:
    where = [*([MoleculeState.molecule_id == molecule_id] if molecule_id is not None else []),
             *([ComputationTask.id == task_id] if task_id is not None else [])]
    out = []
    with get_session() as session:
        tasks = {t.id: t for t in _project_tasks(session, name, TaskType, *where)}
        ids = sorted(j.id for j in stored.latest_successful_jobs(session, tasks).values())
        for start in range(0, len(ids), 500):
            for job, row in session.exec(
                select(ComputationJob, JobResult).join(JobResult, col(JobResult.job_id) == ComputationJob.id)
                .where(col(ComputationJob.id).in_(ids[start:start + 500]))
            ).all():
                if not stored._same_job(row, job):
                    continue
                task, record = tasks[job.task_id], json.loads(row.data_json)
                exclusion = (stored.record_exclusion(record, session.get(MoleculeState, task.state_id))
                             if task.task_type == TaskType.optimization else None)
                out.append(schemas.Result(
                    task_id=task.id, job_id=job.id, parser_version=row.parser_version, orca_version=job.orca_version,
                    energy_eh=record.pop("energy", None), g_minus_e_el_eh=record.pop("free_energy_correction", None),
                    observables=record, exclusion=exclusion,
                ).model_dump(mode="json"))
    return out


def _energies(name: str) -> dict:
    """E (Eh) of every successful singlepoint but NMR and UV/Vis; the relaxed one also G = E + G-E(el).

    G-E(el) is the raw ORCA correction of the successful optimisation the singlepoint depends on (no
    quasi-RRHO), as the extractor uses it; no correction, no G. Any re-parse waits until the session is closed.
    """
    with get_session() as session:
        sps = _project_tasks(session, name, densities.SP_TYPES - {TaskType.singlepoint_nmr, TaskType.singlepoint_uvvis})
        opts = {t.id for t in _project_tasks(session, name, [TaskType.optimization])}
        parents = {t.depends_on_task_id for t in sps if t.task_type == TaskType.singlepoint} & opts
        energies, pending = stored.stored_values(session, {t.id: t.task_type.value for t in sps}, ("energy",))
        corrections, pending_opts = stored.stored_values(
            session, dict.fromkeys(parents, TaskType.optimization.value), ("free_energy_correction",))
    energies.update(stored.resolve_pending(pending, ("energy",)))
    corrections.update(stored.resolve_pending(pending_opts, ("free_energy_correction",)))

    def finite(found: Optional[dict], key: str) -> Optional[float]:
        value = (found or {}).get(key)
        return value if isinstance(value, (int, float)) and math.isfinite(value) else None

    out = {}
    for t in sps:
        energy = finite(energies.get(t.id), "energy")
        if energy is None:
            continue
        correction = (finite(corrections.get(t.depends_on_task_id), "free_energy_correction")
                      if t.task_type == TaskType.singlepoint else None)
        out[t.id] = {"energy": energy, "gibbs": energy + correction if correction is not None else None}
    return {"name": name, "tasks": out}


def _densities(name: str) -> dict:
    """Which successful singlepoints have density cubes to show (``build``: orca_plot must make them first).

    Only where densities were requested and the job folder holds the cube or the .gbw/.densities/.densitiesinfo
    orca_plot rebuilds it from; SpinDens only for an open-shell job.
    """
    with get_session() as session:
        states = {
            st.id: (st, m) for st, m in session.exec(
                select(MoleculeState, Molecule).join(Molecule, MoleculeState.molecule_id == Molecule.id)
                .where(Molecule.project_name == name, species())
            ).all()
            if densities.requested(m, st)
        }
        opts = {state_id: densities.options(m, st) for state_id, (st, m) in states.items()}
        wanted = [t for t in _project_tasks(session, name, densities.SP_TYPES) if t.state_id in states]
        jobs = stored.latest_successful_jobs(session, [t.id for t in wanted])
    found = densities.availability_many([
        (t.id, Path(jobs[t.id].job_path), opts[t.state_id], densities.multiplicity(t.task_type, states[t.state_id][0]) > 1)
        for t in wanted if t.id in jobs and jobs[t.id].job_path
    ])
    return {"name": name, "tasks": {task_id: a for task_id, a in found.items() if a["eldens"] or a["spindens"]}}


def _found(path: Path, filename: str) -> dict:
    return {"path": str(path), "filename": filename, "bytes": path.stat().st_size}


def _cube(name: str, task_id: int, kind: str) -> dict:
    """A singlepoint's ElDens or SpinDens cube, built with orca_plot first when only its densities are kept.

    The cube is cached in the job folder; CubeError when the build fails, CubeBusy (503) while no slot is free.
    """
    with get_session() as session:
        task = next(iter(_project_tasks(session, name, densities.SP_TYPES, ComputationTask.id == task_id)), None)
        if task is None:
            raise Refused(f"No successful singlepoint {task_id} in {name}.", 404)
        state = session.get(MoleculeState, task.state_id)
        molecule = session.get(Molecule, state.molecule_id)
        if not densities.requested(molecule, state):
            raise Refused("Densities were not requested for this molecule.", 404)
        if kind == "spindens" and densities.multiplicity(task.task_type, state) == 1:
            raise Refused("A closed-shell singlepoint has no spin density.", 404)
        opts = densities.options(molecule, state)
        if not opts.wanted[kind]:
            raise Refused(f"density_{kind} was off at submission.", 404)
        job = stored.latest_successful_job(session, task.id)
        version = versions.of(state_metadata(state))

    job_dir = Path(job.job_path) if job is not None and job.job_path else None
    if job_dir is None or not job_dir.is_dir():
        raise Refused("The job folder is no longer on disk.", 404)
    try:
        # The .gbw is read by the orca_plot of the version that wrote it.
        orca = versions.binary(get_active_settings(), version)
    except ValueError as exc:
        raise densities.CubeError(str(exc)) from exc
    path = densities.ensure_cube(job_dir, kind, opts, densities.orca_plot_binary(orca),
                                 versions.dialect(version).plot_menu)
    if path.resolve().parent != job_dir.resolve():
        raise Refused("The cube is not inside the job folder.", 404)
    return _found(path, f"{task_id}_{kind}.cube")


def _task_file(name: str, task_id: int, kind: str) -> dict:
    """The .out of a successful optimisation or singlepoint, or the optimised .xyz, from its latest successful job.

    Named ``mol<id>_<state>_conf<k>_<stem>``, as in the export tree (``<state>__state<id>`` when shared).
    """
    with get_session() as session:
        task = next(iter(_project_tasks(
            session, name, densities.SP_TYPES | {TaskType.optimization}, ComputationTask.id == task_id)), None)
        if task is None:
            raise Refused(f"No successful optimisation or singlepoint {task_id} in {name}.", 404)
        if kind == "xyz" and task.task_type != TaskType.optimization:
            raise Refused("Only an optimisation has an output geometry.", 404)
        state = session.get(MoleculeState, task.state_id)
        shared = stored.shared_descriptions(session.exec(
            select(MoleculeState).where(MoleculeState.molecule_id == state.molecule_id)).all())
        numbers = stored.conformer_numbers(session.exec(select(ComputationTask).where(
            ComputationTask.state_id == task.state_id, ComputationTask.task_type == TaskType.optimization)).all())
        job = stored.latest_successful_job(session, task.id)

    opt_id = task.id if task.task_type == TaskType.optimization else task.depends_on_task_id
    label = re.sub(r"[^A-Za-z0-9._-]+", "_", state.description or "state")
    if (state.molecule_id, state.description) in shared:
        label = f"{label}__state{state.id}"
    job_dir = Path(job.job_path) if job is not None and job.job_path else None
    path = job_dir / _TASK_FILES[kind] if job_dir is not None else None
    if path is None or not path.is_file() or path.resolve().parent != job_dir.resolve():
        raise Refused(f"The {kind} file is no longer on disk.", 404)
    return _found(path, f"mol{state.molecule_id}_{label}_conf{numbers.get(opt_id, 0)}_"
                        f"{_TREE_STEMS[task.task_type.value]}.{kind}")
