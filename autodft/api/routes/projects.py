"""Per-project views, downloads, and the archive and export jobs."""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Callable, Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict
from sqlmodel import col, func, select

from autodft.analysis import densities, spectroscopy
from autodft.analysis.methods import project_methods
from autodft.analysis.state_analysis import analyze_project
from autodft.api import admin_ops, project_jobs
from autodft.api.identity import Identity, current_identity, resolve_project, visible_projects
from autodft.api.routes.common import (
    confirmation_error,
    get_active_settings,
    may_see_project,
    project_is_archived,
    reject_bad_project,
)
from autodft.db import get_session
from autodft.extraction import results as stored
from autodft.extraction.extractor import _TREE_STEMS, PipelineExtractor
from autodft.models import ComputationTask, Molecule, MoleculeState, ProjectJobKind, TaskStatus, TaskType

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/api/projects")
def api_projects(identity: Identity = Depends(current_identity)):
    """List every distinct project name with summary counts."""
    with get_session() as session:
        names = session.exec(
            select(Molecule.project_name).distinct()
        ).all()
        allowed = visible_projects(session, identity)
        if allowed is not None:
            names = [n for n in names if n in set(allowed)]

        out = []
        for name in sorted(names):
            n_mol = session.exec(
                select(func.count()).select_from(Molecule).where(Molecule.project_name == name)
            ).one()
            # Tasks for molecules in this project
            n_tasks = session.exec(
                select(func.count())
                .select_from(ComputationTask)
                .join(MoleculeState, ComputationTask.state_id == MoleculeState.id)
                .join(Molecule, MoleculeState.molecule_id == Molecule.id)
                .where(Molecule.project_name == name)
            ).one()
            n_failed = session.exec(
                select(func.count())
                .select_from(ComputationTask)
                .join(MoleculeState, ComputationTask.state_id == MoleculeState.id)
                .join(Molecule, MoleculeState.molecule_id == Molecule.id)
                .where(Molecule.project_name == name, ComputationTask.status == TaskStatus.failed)
            ).one()
            n_succ = session.exec(
                select(func.count())
                .select_from(ComputationTask)
                .join(MoleculeState, ComputationTask.state_id == MoleculeState.id)
                .join(Molecule, MoleculeState.molecule_id == Molecule.id)
                .where(Molecule.project_name == name, ComputationTask.status == TaskStatus.successful)
            ).one()
            n_arch = session.exec(
                select(func.count())
                .select_from(Molecule)
                .where(Molecule.project_name == name, Molecule.archived == True)  # noqa: E712
            ).one()
            out.append({
                "name": name,
                "molecules": n_mol,
                "tasks_total": n_tasks,
                "tasks_failed": n_failed,
                "tasks_successful": n_succ,
                "archived": n_arch == n_mol and n_mol > 0,
                "protected": admin_ops.is_protected(name),
            })
        return out


@router.get("/api/projects/{name}")
def api_project_detail(
    name: str, identity: Identity = Depends(current_identity),
):
    """Per-project view: molecules, submission progress, and success rate."""
    bad = reject_bad_project(name)
    if bad is not None:
        return bad
    with get_session() as session:
        name = resolve_project(session, identity, name)

    extractor = PipelineExtractor(name)
    progress = extractor.get_submission_progress()
    success = extractor.get_success_rate()

    with get_session() as session:
        mols = session.exec(
            select(Molecule)
            .where(Molecule.project_name == name)
            .order_by(col(Molecule.created_at).desc())
        ).all()
        mol_ids = [m.id for m in mols if m.id is not None]

        # Two grouped queries instead of five COUNTs per molecule. At 3000
        # molecules the per-molecule version measured 9.1 s per request, on a
        # page the dashboard polls every 5 seconds per open tab -- each call
        # holding a threadpool slot and a SQLite connection while the worker
        # competes for the write lock.
        states_per_mol: dict[int, int] = {}
        tasks_per_mol: dict[int, dict[str, int]] = {}
        if mol_ids:
            for molecule_id, count in session.exec(
                select(MoleculeState.molecule_id, func.count())
                .where(col(MoleculeState.molecule_id).in_(mol_ids))
                .group_by(col(MoleculeState.molecule_id))
            ).all():
                states_per_mol[molecule_id] = count

            for molecule_id, status, count in session.exec(
                select(MoleculeState.molecule_id, ComputationTask.status, func.count())
                .select_from(ComputationTask)
                .join(MoleculeState, ComputationTask.state_id == MoleculeState.id)
                .where(col(MoleculeState.molecule_id).in_(mol_ids))
                .group_by(col(MoleculeState.molecule_id), col(ComputationTask.status))
            ).all():
                bucket = tasks_per_mol.setdefault(molecule_id, {})
                key = status.value if hasattr(status, "value") else str(status)
                bucket[key] = bucket.get(key, 0) + count

        mol_rows = []
        for m in mols:
            by_status = tasks_per_mol.get(m.id, {})
            n_tasks = sum(by_status.values())
            n_succ = by_status.get(TaskStatus.successful.value, 0)
            n_failed = by_status.get(TaskStatus.failed.value, 0)
            n_in_flight = (
                by_status.get(TaskStatus.created.value, 0)
                + by_status.get(TaskStatus.pending.value, 0)
            )
            mol_rows.append({
                "id": m.id,
                "smiles": m.smiles,
                "states": states_per_mol.get(m.id, 0),
                "tasks": n_tasks,
                "successful": n_succ,
                "failed": n_failed,
                "in_flight": n_in_flight,
                "done": n_in_flight == 0 and n_tasks > 0,
                "created_at": m.created_at.isoformat() if m.created_at else None,
            })

    # Project-level completion summary. A project is "done" when every
    # task in every molecule has reached a terminal state (successful or
    # failed) — irrespective of which one. `in_flight_molecules` is the
    # count of molecules that still have at least one created/pending
    # task; `in_flight_tasks` is the total of those tasks across the
    # project. `status` is the single label the dashboard renders.
    in_flight_molecules = sum(1 for m in mol_rows if not m["done"])
    in_flight_tasks_total = sum(m["in_flight"] for m in mol_rows)
    total_mols = len(mol_rows)
    if total_mols == 0:
        status = "empty"
    elif in_flight_molecules == 0:
        # All terminal — check whether any are failed
        any_failed = any(m["failed"] > 0 for m in mol_rows)
        status = "complete_with_failures" if any_failed else "complete"
    else:
        status = "running"

    # Project-wide archive / protection flags.
    archived_project = total_mols > 0 and all(bool(getattr(m, "archived", False)) for m in mols)
    return {
        "name": name,
        "status": status,
        "archived": archived_project,
        "protected": admin_ops.is_protected(name),
        "in_flight_molecules": in_flight_molecules,
        "in_flight_tasks": in_flight_tasks_total,
        "completed_molecules": total_mols - in_flight_molecules,
        "total_molecules": total_mols,
        "submission_progress": progress,
        "success_rate": success,
        "molecules": mol_rows,
    }


@router.get("/api/projects/{name}/molecules-detail")
def api_project_molecules_detail(
    name: str, identity: Identity = Depends(current_identity),
):
    """Per-molecule conformer-level breakdown for one project.

    Returns each molecule with an embedded 2-D SVG depiction, the list
    of states (S0 / T1 / ox / red), and per-conformer status for every
    task type spawned from that conformer's optimization. Used by the
    dashboard's "Project Overview → Molecules" subpage.

    Status values per task slot:
        "successful" | "failed" | "pending" | "created" | null (not requested).
    Each conformer = one ``optimization`` task; its dependent singlepoint
    family is looked up via ``ComputationTask.depends_on_task_id``.
    """
    bad = reject_bad_project(name)
    if bad is not None:
        return bad
    with get_session() as session:
        name = resolve_project(session, identity, name)

    # Build the molecule list and gather all the related rows in a few
    # bulk queries — avoid the N+1 trap when a project has many mols.
    with get_session() as session:
        mols = session.exec(
            select(Molecule)
            .where(Molecule.project_name == name)
            .order_by(col(Molecule.id).asc())
        ).all()
        if not mols:
            return {"name": name, "molecules": []}

        mol_ids = [m.id for m in mols if m.id is not None]
        states = session.exec(
            select(MoleculeState).where(col(MoleculeState.molecule_id).in_(mol_ids))
        ).all()
        state_ids = [s.id for s in states if s.id is not None]

        tasks = (
            session.exec(
                select(ComputationTask).where(col(ComputationTask.state_id).in_(state_ids))
            ).all()
            if state_ids else []
        )

        from autodft.extraction import results as stored

        checks = stored.connectivity_by_task(
            session, [t.id for t in tasks if t.task_type == TaskType.optimization],
        )

    # Group helpers
    states_by_mol: dict[int, list[MoleculeState]] = {}
    for s in states:
        states_by_mol.setdefault(s.molecule_id, []).append(s)
    tasks_by_state: dict[int, list[ComputationTask]] = {}
    for t in tasks:
        tasks_by_state.setdefault(t.state_id, []).append(t)

    # task -> dependent tasks (singlepoint family hangs off the opt task)
    deps_by_parent: dict[int, list[ComputationTask]] = {}
    for t in tasks:
        if t.depends_on_task_id is not None:
            deps_by_parent.setdefault(t.depends_on_task_id, []).append(t)

    # Render the molecule list
    out_mols = []
    for m in mols:
        out_states = []
        for st in sorted(states_by_mol.get(m.id, []), key=_state_sort_key):
            opt_tasks = sorted(
                (t for t in tasks_by_state.get(st.id, []) if t.task_type == TaskType.optimization),
                key=lambda t: t.id,
            )
            # Only successful optimisations are numbered, as in the exports.
            numbers = stored.conformer_numbers(opt_tasks)
            conformers = []
            for opt in opt_tasks:
                deps = {d.task_type: d for d in deps_by_parent.get(opt.id, [])}
                conformers.append({
                    "index": numbers.get(opt.id),
                    "optimization":                  opt.status.value,
                    "singlepoint":                   _status_of(deps.get(TaskType.singlepoint)),
                    "singlepoint_vert_ox":           _status_of(deps.get(TaskType.singlepoint_vert_ox)),
                    "singlepoint_vert_red":          _status_of(deps.get(TaskType.singlepoint_vert_red)),
                    "singlepoint_vert_spin_change":  _status_of(deps.get(TaskType.singlepoint_vert_spin_change)),
                    "singlepoint_uvvis":             _status_of(deps.get(TaskType.singlepoint_uvvis)),
                    "singlepoint_nmr":                _status_of(deps.get(TaskType.singlepoint_nmr)),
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
            # Confsearch status for the state — useful when no opt tasks exist yet.
            cs = next((t for t in tasks_by_state.get(st.id, [])
                       if t.task_type == TaskType.confsearch), None)
            out_states.append({
                "id": st.id,
                "description": st.description,
                "charge": st.charge,
                "multiplicity": st.multiplicity,
                "confsearch": _status_of(cs),
                "conformers": conformers,
            })
        out_mols.append({
            "id": m.id,
            "smiles": m.smiles,
            # Structure is rendered client-side via SmilesDrawer to keep
            # the backend free of the X11 / Cairo deps RDKit's Draw
            # module needs on a headless cluster.
            "created_at": m.created_at.isoformat() if m.created_at else None,
            "states": out_states,
        })

    return {"name": name, "molecules": out_mols}


def _project_tasks(session, name: str, task_types, *extra):
    """``(id, task_type, state_id, depends_on_task_id)`` of one project's successful tasks of *task_types*."""
    return session.exec(
        select(
            ComputationTask.id, ComputationTask.task_type, ComputationTask.state_id,
            ComputationTask.depends_on_task_id,
        )
        .join(MoleculeState, ComputationTask.state_id == MoleculeState.id)
        .join(Molecule, MoleculeState.molecule_id == Molecule.id)
        .where(
            Molecule.project_name == name,
            ComputationTask.status == TaskStatus.successful,
            col(ComputationTask.task_type).in_(list(task_types)),
            *extra,
        )
    ).all()


@router.get("/api/projects/{name}/sp-energies")
def api_project_sp_energies(
    name: str, identity: Identity = Depends(current_identity),
):
    """E (Eh) of every successful singlepoint but NMR and UV/Vis; the relaxed one also G = E + G-E(el).

    G-E(el) is the raw ORCA correction of the successful optimisation the
    singlepoint depends on (no quasi-RRHO), as the extractor uses it; no
    correction, no G. Records are read in SQL; any re-parse waits until the
    session is closed.
    """
    bad = reject_bad_project(name)
    if bad is not None:
        return bad
    from autodft.extraction import results as stored

    with get_session() as session:
        name = resolve_project(session, identity, name)
        sps = _project_tasks(
            session, name, densities.SP_TYPES - {TaskType.singlepoint_nmr, TaskType.singlepoint_uvvis},
        )
        opts = {t.id for t in _project_tasks(session, name, [TaskType.optimization])}
        parents = {t.depends_on_task_id for t in sps if t.task_type == TaskType.singlepoint} & opts
        energies, pending = stored.stored_values(session, {t.id: t.task_type.value for t in sps}, ("energy",))
        corrections, pending_opts = stored.stored_values(
            session, dict.fromkeys(parents, TaskType.optimization.value), ("free_energy_correction",),
        )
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
        correction = (
            finite(corrections.get(t.depends_on_task_id), "free_energy_correction")
            if t.task_type == TaskType.singlepoint else None
        )
        out[t.id] = {"energy": energy, "gibbs": energy + correction if correction is not None else None}
    return {"name": name, "tasks": out}


@router.get("/api/projects/{name}/sp-densities")
def api_project_sp_densities(
    name: str, identity: Identity = Depends(current_identity),
):
    """Which successful singlepoints have density cubes to show.

    Only where densities were requested (molecule or state metadata) and the
    job folder holds the cube, or the .gbw/.densities/.densitiesinfo that
    orca_plot rebuilds it from; SpinDens only for an open-shell job. ``build``
    says which of them orca_plot must make first.
    """
    bad = reject_bad_project(name)
    if bad is not None:
        return bad
    from autodft.extraction import results as stored

    with get_session() as session:
        name = resolve_project(session, identity, name)
        states = {
            st.id: (st, m) for st, m in session.exec(
                select(MoleculeState, Molecule)
                .join(Molecule, MoleculeState.molecule_id == Molecule.id)
                .where(Molecule.project_name == name)
            ).all()
            if densities.requested(m, st)
        }
        opts = {state_id: densities.options(m, st) for state_id, (st, m) in states.items()}
        wanted = [t for t in _project_tasks(session, name, densities.SP_TYPES) if t.state_id in states]
        jobs = stored.latest_successful_jobs(session, [t.id for t in wanted])
    checks = [
        (t.id, Path(jobs[t.id].job_path), opts[t.state_id],
         densities.multiplicity(t.task_type, states[t.state_id][0]) > 1)
        for t in wanted if t.id in jobs and jobs[t.id].job_path
    ]

    found = densities.availability_many(checks)
    return {
        "name": name,
        "tasks": {task_id: a for task_id, a in found.items() if a["eldens"] or a["spindens"]},
    }


@router.post("/api/projects/{name}/densities/{task_id}/{kind}")
def api_project_density_cube(
    name: str, task_id: int, kind: str, identity: Identity = Depends(current_identity),
):
    """One singlepoint's ElDens or SpinDens cube, built with orca_plot first when only its densities are kept.

    POST, since it may build: the cube is cached in the job folder, which can
    take minutes on a fine grid. 503 while no build slot is free.
    """
    bad = reject_bad_project(name)
    if bad is not None:
        return bad

    if kind not in densities.KINDS:
        return JSONResponse(status_code=400, content={"detail": f"kind must be one of {', '.join(densities.KINDS)}."})
    with get_session() as session:
        name = resolve_project(session, identity, name)
    return _while_reading(name, lambda: _density_cube(name, task_id, kind))


def _density_cube(name: str, task_id: int, kind: str):
    from autodft.extraction import results as stored

    with get_session() as session:
        task = next(iter(_project_tasks(session, name, densities.SP_TYPES, ComputationTask.id == task_id)), None)
        if task is None:
            return JSONResponse(status_code=404, content={"detail": f"No successful singlepoint {task_id} in {name}."})
        state = session.get(MoleculeState, task.state_id)
        molecule = session.get(Molecule, state.molecule_id)
        if not densities.requested(molecule, state):
            return JSONResponse(status_code=404, content={"detail": "Densities were not requested for this molecule."})
        if kind == "spindens" and densities.multiplicity(task.task_type, state) == 1:
            return JSONResponse(status_code=404, content={"detail": "A closed-shell singlepoint has no spin density."})
        opts = densities.options(molecule, state)
        if not opts.wanted[kind]:
            return JSONResponse(status_code=404, content={"detail": f"density_{kind} was off at submission."})
        job = stored.latest_successful_job(session, task.id)

    job_dir = Path(job.job_path) if job is not None and job.job_path else None
    if job_dir is None or not job_dir.is_dir():
        return JSONResponse(status_code=404, content={"detail": "The job folder is no longer on disk."})
    try:
        path = densities.ensure_cube(
            job_dir, kind, opts, densities.orca_plot_binary(get_active_settings().orca.path),
        )
    except densities.CubeBusy as exc:
        return JSONResponse(status_code=503, content={"detail": str(exc)})
    except densities.CubeError as exc:
        return JSONResponse(status_code=500, content={"detail": str(exc)})
    if path.resolve().parent != job_dir.resolve():
        return JSONResponse(status_code=404, content={"detail": "The cube is not inside the job folder."})
    return _ReadResponse(path, media_type="text/plain", filename=f"{task_id}_{kind}.cube")


class _ReadResponse(FileResponse):
    """A file from a job folder; ends its read once sent or abandoned (see :func:`_while_reading`)."""

    release: Optional[Callable[[], None]] = None

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            if self.release is not None:
                self.release()


def _while_reading(name: str, read: Callable[[], Response]) -> Response:
    """Run *read* as a read the project's archive waits for; 409 while the archive runs."""

    try:
        project_jobs.begin_read(name)
    except project_jobs.JobInProgress as exc:
        return JSONResponse(status_code=409, content={"detail": str(exc)})
    try:
        response = read()
    except BaseException:
        project_jobs.end_read(name)
        raise
    if isinstance(response, _ReadResponse):
        response.release = lambda: project_jobs.end_read(name)
    else:
        project_jobs.end_read(name)
    return response


# What a task offers for download: its output, and an optimisation also its final geometry.
_TASK_FILES = {"out": "output.out", "xyz": "input.xyz"}


@router.get("/api/projects/{name}/tasks/{task_id}/files/{kind}")
def api_project_task_file(
    name: str, task_id: int, kind: str, identity: Identity = Depends(current_identity),
):
    """The .out of a successful optimisation or singlepoint, or the optimised .xyz, from its latest successful job.

    Named ``mol<id>_<state>_conf<k>_<stem>``, as in the export tree (``<state>__state<id>`` when shared).
    """
    bad = reject_bad_project(name)
    if bad is not None:
        return bad
    if kind not in _TASK_FILES:
        return JSONResponse(status_code=400, content={"detail": f"kind must be one of {', '.join(_TASK_FILES)}."})
    with get_session() as session:
        name = resolve_project(session, identity, name)
    return _while_reading(name, lambda: _task_file(name, task_id, kind))


def _task_file(name: str, task_id: int, kind: str):
    from autodft.extraction import results as stored

    with get_session() as session:
        task = next(iter(_project_tasks(
            session, name, densities.SP_TYPES | {TaskType.optimization}, ComputationTask.id == task_id,
        )), None)
        if task is None:
            return JSONResponse(
                status_code=404, content={"detail": f"No successful optimisation or singlepoint {task_id} in {name}."},
            )
        if kind == "xyz" and task.task_type != TaskType.optimization:
            return JSONResponse(status_code=404, content={"detail": "Only an optimisation has an output geometry."})
        state = session.get(MoleculeState, task.state_id)
        shared = stored.shared_descriptions(session.exec(
            select(MoleculeState).where(MoleculeState.molecule_id == state.molecule_id)
        ).all())
        numbers = stored.conformer_numbers(session.exec(
            select(ComputationTask).where(
                ComputationTask.state_id == task.state_id, ComputationTask.task_type == TaskType.optimization,
            )
        ).all())
        job = stored.latest_successful_job(session, task.id)

    opt_id = task.id if task.task_type == TaskType.optimization else task.depends_on_task_id
    conf = numbers.get(opt_id, 0)
    label = re.sub(r"[^A-Za-z0-9._-]+", "_", state.description or "state")
    if (state.molecule_id, state.description) in shared:
        label = f"{label}__state{state.id}"
    filename = f"mol{state.molecule_id}_{label}_conf{conf}_{_TREE_STEMS[task.task_type.value]}.{kind}"
    job_dir = Path(job.job_path) if job is not None and job.job_path else None
    path = job_dir / _TASK_FILES[kind] if job_dir is not None else None
    if path is None or not path.is_file() or path.resolve().parent != job_dir.resolve():
        return JSONResponse(status_code=404, content={"detail": f"The {kind} file is no longer on disk."})
    return _ReadResponse(path, media_type="text/plain", filename=filename)


@router.get("/api/projects/{name}/state-analysis")
def api_project_state_analysis(
    name: str, identity: Identity = Depends(current_identity),
):
    """Per-molecule state analysis for one project.

    Returns triplet energies, redox free energies / E vs SCE in MeCN,
    and 4-point Marcus reorganisation energies for both
    ``lowest_energy`` and ``rmsd_matched`` conformer-selection modes.
    Solvation (MeCN) is detected from the optimisation / singlepoint
    header text — when not present, redox values are reported in
    ΔG only.

    Computation is delegated to ``autodft.analysis.state_analysis`` so
    the CSV/JSON exporters and this endpoint share the same energy
    extraction.
    """
    bad = reject_bad_project(name)
    if bad is not None:
        return bad
    with get_session() as session:
        name = resolve_project(session, identity, name)
    return analyze_project(name)


@router.get("/api/projects/{name}/methods")
def api_project_methods(
    name: str, identity: Identity = Depends(current_identity),
):
    """What a project ran with: headers, settings and their sources, cutoffs,
    the ORCA input of every job type, and the current pipeline config."""
    bad = reject_bad_project(name)
    if bad is not None:
        return bad

    with get_session() as session:
        name = resolve_project(session, identity, name)
        return project_methods(session, get_active_settings(), name)


@router.post("/api/projects/{name}/state-analysis/export")
def api_project_state_analysis_export(
    name: str, identity: Identity = Depends(current_identity),
):
    """Start building the state-analysis XLSX as a background job.

    Sheets: Summary, Lowest Energy, RMSD Matched, Conformers. Energies in
    Hartree (Eh); redox potentials in V vs SCE. Re-parsing every molecule's
    ORCA outputs takes seconds-to-minutes on a large project, so it runs off
    the request like the other exports: returns **202** with the job, then
    poll ``GET /api/projects/{name}/jobs`` and download via
    ``GET /api/jobs/{id}/download``. Works on archived projects too (the
    workbook is rebuilt from the frozen archive CSV).
    """
    bad = reject_bad_project(name)
    if bad is not None:
        return bad
    with get_session() as session:
        name = resolve_project(session, identity, name)

    try:
        settings = get_active_settings()
        with get_session() as session:
            project_jobs.assert_no_active_job(session, name)
        job = project_jobs.start_job(
            owner_id=identity.user_id,
            qualified_name=name,
            kind=ProjectJobKind.export_xlsx,
            params={},
            settings=settings,
        )
        return JSONResponse(status_code=202, content={"project": name, "job": job})
    except project_jobs.JobInProgress as exc:
        return JSONResponse(status_code=409, content={"detail": str(exc)})
    except project_jobs.ProjectGone as exc:
        return JSONResponse(status_code=404, content={"detail": str(exc)})
    except Exception as exc:
        logger.exception("Could not start XLSX export for project %r", name)
        return JSONResponse(
            status_code=500,
            content={"detail": f"XLSX export failed to start: {type(exc).__name__}: {exc}"},
        )


@router.get("/api/projects/{name}/photophysics")
def api_project_photophysics(
    name: str, molecule_id: Optional[int] = None,
    identity: Identity = Depends(current_identity),
):
    """UV/Vis, IR and NMR for every molecule submitted with those categories.

    Without ``molecule_id``: one summary per molecule (counts, weighting,
    strongest band). With it: that molecule's sticks and Boltzmann weights
    (298.15 K); the dashboard broadens them.
    """
    bad = reject_bad_project(name)
    if bad is not None:
        return bad
    with get_session() as session:
        name = resolve_project(session, identity, name)

    return spectroscopy.analyze_spectra(name, molecule_id=molecule_id)


def _status_of(task: Optional[ComputationTask]) -> Optional[str]:
    return task.status.value if task is not None else None


def _combined_status(tasks: list[ComputationTask]) -> Optional[str]:
    """One status for several tasks: failed, else pending, else created, else successful."""
    if not tasks:
        return None
    statuses = {t.status for t in tasks}
    for status in (TaskStatus.failed, TaskStatus.pending, TaskStatus.created):
        if status in statuses:
            return status.value
    return TaskStatus.successful.value


_STATE_ORDER = {"S0": 0, "S1": 1, "T1": 2, "T1_esd": 3, "ox": 4, "red": 5}


def _state_sort_key(s: MoleculeState) -> tuple[int, str]:
    return (_STATE_ORDER.get(s.description, 99), s.description)


class ArchiveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # The qualified project name, typed back as for a wipe.
    confirm: str = ""
    all_conformers: bool = False
    keep_gbw: bool = False


@router.post("/api/projects/{name}/archive")
def api_project_archive(
    name: str, body: ArchiveRequest, identity: Identity = Depends(current_identity),
):
    """Start "Export and Delete" of one project as a background job.

    Writes the export tree into ``<export_data>/<name>/`` (summary files
    and ``molecules/``; see ``PipelineExtractor.export_tree``), then deletes
    every ``<comp_data>/mol_<id>/`` belonging to the project and flips
    ``Molecule.archived = True`` on every row.

    The work runs on a background thread so it survives the browser closing;
    poll ``GET /api/projects/{name}/jobs`` for progress. Returns **202** with
    the created job.

    Refuses with 4xx when:
    * ``confirm`` is not the project name exactly (400)
    * the project is ``"default"`` (protected — never archivable)
    * the project doesn't exist (404)
    * the project is already archived (409)
    * the project already has a background job in flight (409)

    The job fails, touching nothing, while an NMR molecule's reference is
    still pending -- the frozen shift would stay null forever.
    """
    bad = reject_bad_project(name)
    if bad is not None:
        return bad
    with get_session() as session:
        name = resolve_project(session, identity, name)

    if body.confirm != name:
        return confirmation_error(name, body.confirm)

    if admin_ops.is_protected(name):
        return JSONResponse(
            status_code=409,
            content={"detail": f"Project {name!r} is protected and cannot be archived."},
        )

    try:
        settings = get_active_settings()

        with get_session() as session:
            project_jobs.assert_no_active_job(session, name)
            state = project_is_archived(session, name)
            if state is None:
                return JSONResponse(status_code=404, content={"detail": f"Project {name!r} has no molecules"})
            if state is True:
                return JSONResponse(status_code=409, content={"detail": f"Project {name!r} is already archived."})

        job = project_jobs.start_job(
            owner_id=identity.user_id,
            qualified_name=name,
            kind=ProjectJobKind.archive,
            params={"all_conformers": body.all_conformers, "keep_gbw": body.keep_gbw},
            settings=settings,
        )
        return JSONResponse(status_code=202, content={"project": name, "job": job})
    except project_jobs.JobInProgress as exc:
        return JSONResponse(status_code=409, content={"detail": str(exc)})
    except project_jobs.ProjectGone as exc:
        return JSONResponse(status_code=404, content={"detail": str(exc)})
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"detail": str(exc)})
    except Exception as exc:
        logger.exception("Could not start archive for project %r", name)
        return JSONResponse(
            status_code=500,
            content={"detail": f"Archive failed to start: {type(exc).__name__}: {exc}"},
        )


# Export format -> the background-job kind that produces it. `xlsx` is the
# state-analysis workbook; `photophysics` and `reactivity` are workbook + JSON;
# the rest come off the PipelineExtractor.
_EXPORT_KINDS = {
    "csv": ProjectJobKind.export_csv,
    "json": ProjectJobKind.export_json,
    "files": ProjectJobKind.export_files,
    "xlsx": ProjectJobKind.export_xlsx,
    "photophysics": ProjectJobKind.export_photophysics,
    "reactivity": ProjectJobKind.export_reactivity,
}


@router.post("/api/projects/{name}/export")
def api_project_export(
    name: str,
    format: str = Query("csv"),
    all_conformers: bool = Query(False),
    keep_gbw: bool = Query(False),
    identity: Identity = Depends(current_identity),
):
    """Start an export for one project as a background job.

    Writes into ``<export_data>/<name>/``. Format: ``files`` -> the export
    tree ("Export Project": summary files plus ``molecules/``, replacing a
    previous one; ``keep_gbw`` adds singlepoint ``.gbw`` files); ``csv`` ->
    ``<name>.csv``; ``json`` -> ``<name>.json``; ``xlsx`` -> the
    state-analysis workbook.

    The work runs on a background thread so it survives the browser closing;
    poll ``GET /api/projects/{name}/jobs`` and download the result via
    ``GET /api/jobs/{id}/download``. Returns **202** with the created job.

    ``csv`` / ``json`` / ``files`` need the on-disk ORCA outputs, so an
    archived project is refused (409); ``xlsx`` is built from the frozen
    archive CSV and is allowed. ``photophysics`` -> the photophysics workbook
    plus JSON, allowed for archived projects (served from the frozen
    payload). ``reactivity`` -> the reactivity workbook plus JSON, refused
    for archived projects like ``csv``. A project with a job already in
    flight is refused (409).
    """
    bad = reject_bad_project(name)
    if bad is not None:
        return bad
    with get_session() as session:
        name = resolve_project(session, identity, name)

    kind = _EXPORT_KINDS.get(format)
    if kind is None:
        return JSONResponse(status_code=400, content={"detail": f"Unknown format {format!r}"})

    try:
        settings = get_active_settings()

        with get_session() as session:
            project_jobs.assert_no_active_job(session, name)
            state = project_is_archived(session, name)
            if state is None:
                return JSONResponse(status_code=404, content={"detail": f"Project {name!r} has no molecules"})
            if state is True and kind not in (ProjectJobKind.export_xlsx, ProjectJobKind.export_photophysics):
                return JSONResponse(
                    status_code=409,
                    content={"detail": f"Project {name!r} is archived — source files are no longer on disk."},
                )

        job = project_jobs.start_job(
            owner_id=identity.user_id,
            qualified_name=name,
            kind=kind,
            params={"all_conformers": all_conformers,
                    **({"keep_gbw": keep_gbw} if kind == ProjectJobKind.export_files else {})},
            settings=settings,
        )
        return JSONResponse(status_code=202, content={"project": name, "job": job})
    except project_jobs.JobInProgress as exc:
        return JSONResponse(status_code=409, content={"detail": str(exc)})
    except project_jobs.ProjectGone as exc:
        return JSONResponse(status_code=404, content={"detail": str(exc)})
    except Exception as exc:
        logger.exception("Could not start export for project %r (format=%r)", name, format)
        return JSONResponse(
            status_code=500,
            content={"detail": f"Export failed to start: {type(exc).__name__}: {exc}"},
        )


@router.get("/api/projects/{name}/jobs")
def api_project_jobs(name: str, identity: Identity = Depends(current_identity)):
    """Recent background jobs for one project, newest first.

    ``active`` is the job currently running (or null). Used by the dashboard
    to disable the project's controls and poll progress while one runs.
    """
    bad = reject_bad_project(name)
    if bad is not None:
        return bad

    with get_session() as session:
        name = resolve_project(session, identity, name)
        jobs = [project_jobs.serialize(j) for j in project_jobs.list_jobs(session, name)]
    active = next((j for j in jobs if j["status"] == "running"), None)
    return {"project": name, "active": active, "jobs": jobs}


@router.get("/api/jobs/{job_id}")
def api_job_detail(job_id: int, identity: Identity = Depends(current_identity)):
    """One background job, scoped to a caller who may see its project."""

    with get_session() as session:
        job = project_jobs.get_job(session, job_id)
        if job is None or not may_see_project(session, identity, job.qualified_name):
            return JSONResponse(status_code=404, content={"detail": f"Job {job_id} not found"})
        return project_jobs.serialize(job)


@router.get("/api/jobs/{job_id}/download")
def api_job_download(job_id: int, identity: Identity = Depends(current_identity)):
    """Stream the file a finished export produced.

    Only for successful jobs whose result is a single downloadable file
    (csv / json / xlsx). ``files`` exports and archives produce a directory
    tree on the server and answer 400 here.
    """

    with get_session() as session:
        job = project_jobs.get_job(session, job_id)
        if job is None or not may_see_project(session, identity, job.qualified_name):
            return JSONResponse(status_code=404, content={"detail": f"Job {job_id} not found"})
        result = project_jobs.serialize(job)["result"] or {}
        status = job.status.value

    if status != "successful":
        return JSONResponse(status_code=409, content={"detail": f"Job {job_id} is {status}, not successful."})
    if not result.get("downloadable") or not result.get("path"):
        return JSONResponse(
            status_code=400,
            content={"detail": "This job did not produce a single downloadable file."},
        )
    path = Path(result["path"])
    if not path.is_file():
        return JSONResponse(status_code=404, content={"detail": "The produced file is no longer on disk."})
    return FileResponse(path, filename=path.name)
