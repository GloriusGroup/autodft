"""The library surface every interface calls: submit, status, search, results, export, rerun and cancel.

Each verb takes the caller's Identity, opens its own session, returns JSON-serialisable data
and raises refusals (autodft.refusals.Refused); only ``results(view="file")`` may also raise
``densities.CubeError``, a fault (500), when orca_plot cannot build a cube.
"""

from __future__ import annotations

import json
import logging
import math
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from sqlmodel import col, func, select

from autodft import accounts, categories, paths, schemas
from autodft.analysis import densities, spectroscopy
from autodft.analysis import transition_states as ts_results
from autodft.analysis.methods import project_methods
from autodft.analysis.state_analysis import analyze_project
from autodft.api import admin_ops, project_jobs, ts_ops
from autodft.api.identity import (
    Identity, may_see_project, require_admin, require_molecule, resolve_project, scope_jobs, scope_molecules,
    scope_tasks, visible_entrypoints, visible_projects,
)
from autodft.api.submission import (
    SubmissionRefused, category_flags, check_header_access, check_molecule, check_nbo, check_options,
    HEADER_SLOTS, new_entrypoint, queue_entries, reject_reason, rejection_code, submission_settings, target_project,
)
from autodft.config import get_active_settings
from autodft.controller_lock import lock_path
from autodft.db import get_session
from autodft.engine import circuit_breaker, entrypoint_processor, submission_hold
from autodft.engine.entrypoint_processor import MAX_SMILES_LEN
from autodft.engine import transition_states as ts_engine
from autodft.engine.transition_states import reaction_options
from autodft.extraction import results as stored
from autodft.extraction.extractor import TREE_STEMS
from autodft.models import (
    CalculationEntrypoint, ComputationHeader, ComputationJob, ComputationTask, JobResult, Molecule, MoleculeState,
    ProjectJobKind, TaskStatus, TaskType,
)
from autodft.models.entrypoint import entry_project_column
from autodft.models.enums import SLURM_STATUS_GROUPS
from autodft.models.molecule import project_is_archived, species
from autodft.models.state import state_metadata, state_order
from autodft.models.ts_reaction import LIVE, STATUSES as REACTION_STATUSES, TsReaction
from autodft.qm.orca import versions
from autodft.qm.orca.advanced import is_legacy_header, method_label, stored_method_settings
from autodft.qm.orca.parser import failed_checks, orca_error
from autodft.refusals import Refused, confirmation_mismatch, see
from autodft.schemas import Submission
from autodft.ts import endpoints

logger = logging.getLogger(__name__)

# The workflow markers the reconcilers write into a state's metadata (engine.photophysics.mark).
PROGRESS = ("esd_seed", "esd_done", "esd_skipped", "s0_seed", "s0_verticals")
_OPEN = (TaskStatus.created, TaskStatus.pending)
# What a task offers as a file: its output, an optimisation also its final geometry.
_TASK_FILES = {"out": "output.out", "xyz": "input.xyz"}
# A conformer search's ensemble, its xyz.
_ENSEMBLE = "input.finalensemble.xyz"
# What a reaction offers as a file, from a host task's job folder.
REACTION_FILES = {"out": "output.out", "mep": "input_MEP_trj.xyz", "irc": "input_IRC_Full_trj.xyz",
                   "interp": ts_results.NEB_INTERP}


def project_name(caller: Identity, name: str) -> str:
    """*name* (``owner/project``, ``owner:project`` or bare) as the qualified project *caller* may use."""
    paths.validate_qualified_project_name(name)
    with get_session() as session:
        return resolve_project(session, caller, name)


# ======================================================================
# status
# ======================================================================


def status(caller: Identity, *, project: Optional[str] = None, molecule_id: Optional[int] = None,
           reaction_id: Optional[int] = None, operation_id: Optional[int] = None,
           view: Literal["summary", "molecules", "extend"] = "summary") -> dict:
    """No target: overview with ``cluster``. project: its detail, per-conformer task status (view="molecules")
    or what Extend may add (view="extend"). molecule_id: ``{"molecule": Molecule, "tasks": [Task]}``.
    reaction_id (of *project* if given): the reaction. operation_id: the Operation."""
    if view not in ("summary", "molecules", "extend"):
        raise Refused("view must be one of: summary, molecules, extend.")
    targets = [k for k, v in (("molecule_id", molecule_id), ("reaction_id", reaction_id),
                              ("operation_id", operation_id)) if v is not None]
    if len(targets) > 1 or (targets and view != "summary") \
            or (project is not None and targets not in ([], ["reaction_id"])):
        raise Refused("Give one of molecule_id, reaction_id or operation_id, with no view; "
                      "only reaction_id takes a project.")
    if project is None and view != "summary":
        raise Refused(f"view={view!r} needs a project.")
    if molecule_id is not None:
        return _molecule(caller, molecule_id)
    if operation_id is not None:
        return _operation(caller, operation_id)
    if reaction_id is not None:
        return _reaction_detail(caller, reaction_id, project)
    if project is None:
        return _overview(caller)
    name = project_name(caller, project)
    if view == "extend":
        with get_session() as session:
            return _extend_scope(session, name)
    return _conformer_status(name) if view == "molecules" else _project(name)


def _operation(caller: Identity, operation_id: int) -> dict:
    with get_session() as session:
        job = project_jobs.get_job(session, operation_id)
        if job is None or not may_see_project(session, caller, job.qualified_name):
            raise Refused(f"Job {operation_id} not found; search kind operations (with project) lists them.", 404)
        return project_jobs.serialize(job)


def reaction_of(session, caller: Identity, reaction_id: int, name: Optional[str]) -> TsReaction:
    """The reaction *caller* may see, of project *name* when given; 404 otherwise."""
    reaction = session.get(TsReaction, reaction_id)
    if reaction is None or (name is not None and reaction.project_name != name) \
            or not may_see_project(session, caller, reaction.project_name):
        raise Refused(f"No reaction {reaction_id}{f' in {name}' if name else ''}; search kind reactions (with "
                      "project) lists their ids.", 404)
    return reaction


def _reaction_detail(caller: Identity, reaction_id: int, project: Optional[str]) -> dict:
    """The list row (live stage and status), spin sets, active bonds and cached results."""
    name = project_name(caller, project) if project is not None else None
    with get_session() as session:
        reaction = reaction_of(session, caller, reaction_id, name)
        [row] = reaction_rows(session, [reaction])
    bonds = json.loads(reaction.active_bonds_json) if reaction.active_bonds_json else None
    return {
        **row,
        "spin_sets": json.loads(reaction.spin_sets_json) if reaction.spin_sets_json else None,
        "active_bonds": {k: bonds.get(k) for k in ("formed", "broken", "mode")} if bonds else None,
        "mapped_smiles": reaction_options(reaction).get("mapped_smiles"),
        "results": reaction_payload(reaction),
    }


def reaction_payload(reaction: TsReaction) -> dict:
    return json.loads(reaction.results_json) if reaction.results_json else {}


def _kcal(barriers: Optional[dict], side: str, key: str) -> Optional[float]:
    return ((barriers or {}).get(side) or {}).get(key)


def _reaction_energy(payload: dict) -> Optional[dict]:
    """ΔE_r and ΔG_r from the species alone, before the TS has its barriers."""
    sides = payload.get("species")
    if not sides:
        return None
    energies = {side: [ts_results.Energies(s.get("e_sp"), s.get("g")) for s in sides[side]]
                for side in ("reactants", "products")}
    return ts_results.barriers(ts_results.Energies(None, None), energies["reactants"], energies["products"],
                               bool(payload.get("solvated")))["reaction"]


def reaction_rows(session, reactions: list[TsReaction]) -> list[dict]:
    """Each reaction's :func:`reaction_row`."""
    counts: dict = {}
    hosts = [r.host_molecule_id for r in reactions]
    for molecule_id, task_status, n in session.exec(
        select(MoleculeState.molecule_id, ComputationTask.status, func.count())
        .select_from(ComputationTask).join(MoleculeState, ComputationTask.state_id == MoleculeState.id)
        .where(col(MoleculeState.molecule_id).in_(hosts))
        .group_by(col(MoleculeState.molecule_id), col(ComputationTask.status))
    ).all() if hosts else []:
        counts.setdefault(molecule_id, {})[getattr(task_status, "value", task_status)] = n
    started: dict = {}
    for molecule_id, inputs, created in session.exec(
        select(MoleculeState.molecule_id, ComputationTask.inputs_json, ComputationTask.created_at)
        .select_from(ComputationTask).join(MoleculeState, ComputationTask.state_id == MoleculeState.id)
        .where(col(MoleculeState.molecule_id).in_(hosts))
    ).all() if hosts else []:
        stage = json.loads(inputs).get("stage") if inputs else None
        key = (molecule_id, stage)
        started[key] = min(started.get(key, created), created)
    rows = []
    for r in reactions:
        state = ts_engine.host_state(session, r)
        # A stage without tasks (mapping, done) began when the reaction last moved.
        began = started.get((r.host_molecule_id, r.stage)) or r.updated_at
        rows.append({**reaction_row(r, session.get(Molecule, r.host_molecule_id), counts),
                     "method": _method(session, state) if state is not None else None,
                     "stage_started_at": _rfc3339(began)})
    return rows


def _rfc3339(value: Optional[datetime]) -> Optional[str]:
    """*value*, stored in UTC, with its offset."""
    if value is None:
        return None
    return (value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)).isoformat()


def _method(session, state: MoleculeState) -> Optional[str]:
    """*state*'s singlepoint method and solvation, e.g. ``wB97X-D3/def2-TZVP, CPCM(MeCN)``."""
    header = session.get(ComputationHeader, state.singlepoint_header_id) if state.singlepoint_header_id else None
    return method_label(header.header_text, state_metadata(state)) if header is not None else None


def reaction_row(reaction: TsReaction, host: Optional[Molecule], counts: dict) -> dict:
    """One reaction as the list shows it (*counts*: {host id: {task status: n}}); a live reaction whose host is
    archived reads ``archived`` (T12-9)."""
    payload = reaction_payload(reaction)
    archived = bool(host is not None and host.archived)
    reactant_ids, product_ids = json.loads(reaction.reactant_state_ids), json.loads(reaction.product_state_ids)
    b = payload.get("barriers") or {"reaction": _reaction_energy(payload)}
    reported = next((c for c in payload.get("conformers", []) if c.get("reported")), None)
    by_status = counts.get(reaction.host_molecule_id, {})
    return {
        "id": reaction.id, "project": reaction.project_name, "reaction": host.smiles if host is not None else None,
        "host_molecule_id": reaction.host_molecule_id, "kind": endpoints.kind(len(reactant_ids), len(product_ids)),
        "reactant_state_ids": reactant_ids, "product_state_ids": product_ids,
        "charge": reaction.charge, "multiplicity": reaction.multiplicity, "orca_version": reaction.orca_version,
        "neb_level": reaction.neb_level, "stage": reaction.stage,
        "status": "archived" if archived and reaction.status in LIVE else reaction.status,
        "archived": archived, "flag": reaction.flag, "error": reaction.error,
        "tasks": {"total": sum(by_status.values()),
                  "successful": by_status.get(TaskStatus.successful.value, 0),
                  "failed": by_status.get(TaskStatus.failed.value, 0),
                  "open": by_status.get(TaskStatus.created.value, 0) + by_status.get(TaskStatus.pending.value, 0)},
        "summary": {
            "dG_fwd_kcal": _kcal(b, "forward", "dG_kcal"), "dE_fwd_kcal": _kcal(b, "forward", "dE_kcal"),
            "dG_rev_kcal": _kcal(b, "reverse", "dG_kcal"), "dE_rev_kcal": _kcal(b, "reverse", "dE_kcal"),
            "dG_r_kcal": _kcal(b, "reaction", "dG_kcal"), "dE_r_kcal": _kcal(b, "reaction", "dE_kcal"),
            "imaginary_cm": reported.get("imaginary_cm") if reported else None,
            "irc": (payload.get("irc") or {}).get("verdict"),
            "conformers": len(payload.get("conformers", [])),
            "reported_conformer": payload.get("reported_conformer"),
            "neb_barrier_kcal": (payload.get("neb") or {}).get("barrier_kcal"),
            "no_barrier": payload.get("no_barrier"), "warnings": payload.get("warnings", []),
        },
        "created_at": _iso(reaction.created_at), "updated_at": _iso(reaction.updated_at),
    }


def _extend_scope(session, name: str) -> dict:
    """What a project's molecules already have, for Extend: headers, Advanced settings, categories, states, options."""
    molecules = session.exec(select(Molecule).where(Molecule.project_name == name, species())).all()
    live = [m for m in molecules if not m.archived]
    ids = [m.id for m in live]
    states = session.exec(select(MoleculeState).where(col(MoleculeState.molecule_id).in_(ids))).all() if ids else []
    s0 = [st for st in states if st.description == "S0"]
    header_sets = {(st.confsearch_header_id, st.optimization_header_id, st.singlepoint_header_id) for st in s0}
    headers = None
    if len(header_sets) == 1:
        rows = [session.get(ComputationHeader, hid) if hid is not None else None for hid in next(iter(header_sets))]
        headers = dict(zip(("confsearch", "optimization", "singlepoint"),
                           ({"id": r.id, "text": r.header_text} if r else None for r in rows)))
    tolerances = {stored.imaginary_cutoff(st) for st in s0}
    orca_versions = sorted({versions.of(state_metadata(st)) for st in s0})
    have: dict[str, int] = {}
    options: dict = {}
    first: dict = {}
    method_sets = []
    for st in s0:
        metadata = state_metadata(st)
        first = first or metadata
        settings = stored_method_settings(metadata)
        if settings not in method_sets:
            method_sets.append(settings)
        for key in categories.requested(metadata):
            have[key] = have.get(key, 0) + 1
            if key not in options:
                options[key] = {name: metadata.get(name, default)
                                for name, default in categories.OPTIONS.get(key, {}).items()}
                if key == categories.ESD:
                    options[key][categories.ESD_HT] = bool(metadata.get(categories.ESD_HT))
    counts: dict[str, int] = {}
    conformers: dict[str, int] = {"S0": first.get("max_conformers_S0", 1)}
    for st in states:
        metadata = state_metadata(st)
        # ESD's own triplet "T1" (ESD without request_T1) is the molecule's T1 as well.
        if st.description in ("T1", "ox", "red"):
            counts[st.description] = counts.get(st.description, 0) + 1
            if not metadata.get("esd_role"):
                conformers.setdefault(st.description, metadata.get(f"max_conformers_{st.description}", 1))
    n = len(live)

    def share(count: int) -> str:
        return "all" if n and count == n else "some" if count else "none"

    reason = None
    if not live:
        reason = "The project has no molecules left to extend (all archived)." if molecules else "The project is empty."
    elif headers is None:
        reason = "The project's molecules use more than one header set; extend is only possible with one."
    elif len(method_sets) > 1:
        reason = ("The project's molecules use more than one set of Advanced method settings; "
                  "extend is only possible with one.")
    return {
        "project": name,
        "molecules": n,
        "archived": len(molecules) - n,
        "extendable": reason is None,
        "reason": reason,
        "headers": headers,
        # Each extension takes its own S0's; None for a legacy project.
        "advanced": first.get("advanced"),
        # The ORCA versions the molecules run on; each extension keeps its own molecule's.
        "orca_versions": orca_versions,
        # S0's cutoff, which each extension keeps; None when the molecules differ.
        "imag_freq_tolerance": next(iter(tolerances)) if len(tolerances) == 1 else None,
        "categories": {key: share(have.get(key, 0)) for key in categories.CATEGORIES},
        "options": options,
        "states": {d: share(counts.get(d, 0)) for d in ("T1", "ox", "red")},
        "max_conformers": conformers,
        "settings": {
            "request_singlepoint": categories.request_flag(first, "request_singlepoint"),
            "request_singlepoint_vertical_excitations": categories.request_flag(
                first, "request_singlepoint_vertical_excitations"),
            "request_confsearch": bool(headers and headers["confsearch"]),
        },
        "submit_only": list(categories.SUBMIT_ONLY),
        "smiles": [m.smiles for m in live],
    }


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
        reactions = Counter(r.status for r in _visible_reactions(session, caller))
        open_tasks = dict(session.exec(_with_projects(
            select(Molecule.project_name, func.count()).select_from(ComputationTask), session, caller)
            .where(col(ComputationTask.status).in_([TaskStatus.created, TaskStatus.pending]))
            .group_by(Molecule.project_name)).all())
        runtimes = _typical_runtimes(session, caller)
        open_molecules: dict = {}
        for project, molecule_id, smiles in session.exec(_with_projects(
            select(Molecule.project_name, Molecule.id, Molecule.smiles).select_from(ComputationTask), session, caller)
            .where(col(ComputationTask.status).in_([TaskStatus.created, TaskStatus.pending]))
            .distinct().order_by(Molecule.project_name, Molecule.id)).all():
            entry = open_molecules.setdefault(project, {"count": 0, "molecules": []})
            entry["count"] += 1
            if len(entry["molecules"]) < _OPEN_MOLECULES_SHOWN:
                entry["molecules"].append({"id": molecule_id, "smiles": smiles})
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
        "server_time": _rfc3339(datetime.now(timezone.utc)),
        "open_tasks": open_tasks,
        "open_molecules": open_molecules,
        "typical_runtime_minutes": runtimes,
        "reactions": {"total": sum(reactions.values()), **{s: reactions.get(s, 0) for s in REACTION_STATUSES}},
        "cluster": {"breaker_tripped": tripped,
                    "submissions_held": submission_hold.read_state(data_path) is not None,
                    "queued_entrypoints": len(queued)},
    }


# Molecules with open work the overview names per project.
_OPEN_MOLECULES_SHOWN = 10
# The latest finished jobs a typical runtime is the median of.
_RUNTIME_JOBS = 2000


def _with_projects(statement, session, caller: Identity):
    """*statement* on ``computation_tasks`` joined to its molecules, within the projects *caller* may see."""
    names = visible_projects(session, caller)
    statement = (statement.join(MoleculeState, col(MoleculeState.id) == col(ComputationTask.state_id))
                 .join(Molecule, col(Molecule.id) == col(MoleculeState.molecule_id)))
    return statement if names is None else statement.where(col(Molecule.project_name).in_(names or [""]))


def _typical_runtimes(session, caller: Identity) -> dict:
    """Per task type, the median minutes and count of *caller*'s latest successful jobs."""
    spans: dict = {}
    for task_type, start, end in session.exec(_with_projects(
        select(ComputationTask.task_type, ComputationJob.time_start, ComputationJob.time_end)
        .select_from(ComputationJob).join(ComputationTask, col(ComputationTask.id) == col(ComputationJob.task_id)),
        session, caller,
    ).where(ComputationJob.success == True, col(ComputationJob.time_start).is_not(None),  # noqa: E712
            col(ComputationJob.time_end).is_not(None))
        .order_by(col(ComputationJob.id).desc()).limit(_RUNTIME_JOBS)).all():
        spans.setdefault(getattr(task_type, "value", task_type), []).append((end - start).total_seconds() / 60)
    return {t: {"median": round(statistics.median(v), 1), "jobs": len(v)} for t, v in sorted(spans.items())}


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
        entries = session.exec(select(CalculationEntrypoint.time_started)
                               .where(accounts.in_project(session, name))).all()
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


def _orca_error(job: ComputationJob) -> Optional[str]:
    """A failed job's ORCA error, read from its output."""
    return orca_error(job.job_path) if job.success is False and job.job_path else None


def task_view(session, task: ComputationTask, molecule_id: int, connectivity: Optional[dict] = None) -> schemas.Task:
    jobs = session.exec(select(ComputationJob).where(ComputationJob.task_id == task.id)
                        .order_by(col(ComputationJob.id))).all()
    return schemas.Task(
        id=task.id, molecule_id=molecule_id, state_id=task.state_id, type=task.task_type, status=task.status,
        depends_on=task.depends_on_task_id, input_geometry_id=task.input_geometry_id,
        output_geometry_id=task.output_geometry_id, created_at=task.created_at, connectivity=connectivity,
        jobs=[{"id": j.id, "attempt": j.attempt, "slurm_jobid": j.slurm_jobid, "slurm_status": j.slurm_status,
               "success": j.success, "failed_checks": sorted(failed_checks(j.fail_reason)),
               "fail_reason": j.fail_reason, "orca_error": _orca_error(j), "retry_actions": stored.retry_actions(j),
               "orca_version": j.orca_version, "path": j.job_path,
               "started": j.time_start, "ended": j.time_end, "counts": j.attempt > (task.retry_base or 0)}
              for j in jobs])


# ======================================================================
# search
# ======================================================================

SearchKind = Literal["projects", "molecules", "tasks", "jobs", "queue", "failed_submissions", "operations",
                     "reactions", "headers"]


def search(caller: Identity, kind: SearchKind, *, project: Optional[str] = None, status: Optional[str] = None,
           type: Optional[str] = None, task_id: Optional[int] = None, limit: Optional[int] = 50,
           offset: int = 0) -> dict:
    """``{"items": [...], "total": int}``, newest first but projects (by name), the queue (by priority) and
    reactions (by id); *total* counts every match, *limit* None lists them all. operations need *project*; jobs
    take *task_id*; headers take *type* (their kind) and status="all" (admin: the deleted too)."""
    if kind not in _SEARCHES:
        raise Refused(f"kind must be one of: {', '.join(_SEARCHES)}.")
    if (limit is not None and limit < 1) or offset < 0:
        raise Refused("limit must be at least 1 (or None for all) and offset at least 0.")
    extra = {k for k, v in (("project", project), ("status", status), ("type", type), ("task_id", task_id))
             if v is not None and v != ""} - _FILTERS[kind]
    if extra:
        raise Refused(f"{kind} takes no {', '.join(sorted(extra))} filter.")
    name = project_name(caller, project) if project else None
    with get_session() as session:
        items, total = _SEARCHES[kind](session, caller, name, status, type, limit, offset,
                                       **({"task_id": task_id} if task_id is not None else {}))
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
        **({"orca_error": _task_orca_error(session, t.id)} if t.status == TaskStatus.failed else {}),
    } for t in tasks], total


def _task_orca_error(session, task_id: int) -> Optional[str]:
    """The ORCA error of a failed task's latest job that ran."""
    job = session.exec(select(ComputationJob).where(ComputationJob.task_id == task_id,
                                                    col(ComputationJob.job_path).is_not(None))
                       .order_by(col(ComputationJob.attempt).desc(), col(ComputationJob.id).desc())).first()
    return _orca_error(job) if job is not None else None


def _jobs(session, caller, name, status, type, limit, offset, task_id=None):
    """*status*: a SLURM state or a SLURM_STATUS_GROUPS name."""
    where = [col(ComputationJob.slurm_status).in_(SLURM_STATUS_GROUPS.get(status, {status}))] if status else []
    if name:
        where.append(col(ComputationJob.task_id).in_(_task_ids(name)))
    if task_id is not None:
        where.append(ComputationJob.task_id == task_id)
    jobs, total = _sql_page(
        session, scope_jobs(select(ComputationJob), session, caller).where(*where).order_by(col(ComputationJob.id).desc()),
        scope_jobs(select(func.count()).select_from(ComputationJob), session, caller).where(*where), limit, offset)
    return [{
        "id": j.id, "task_id": j.task_id, "attempt": j.attempt, "slurm_jobid": j.slurm_jobid,
        "slurm_status": j.slurm_status, "success": j.success, "fail_reason": j.fail_reason,
        "orca_error": _orca_error(j), "time_start": _iso(j.time_start), "time_end": _iso(j.time_end),
    } for j in jobs], total


def _entries(session, caller, name, where, order):
    if name:
        where = where & accounts.in_project(session, name)
    return visible_entrypoints(session.exec(select(CalculationEntrypoint).where(where).order_by(*order)).all(),
                               session, caller)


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


def _visible_reactions(session, caller: Identity, name: Optional[str] = None) -> list[TsReaction]:
    """*name*'s TS reactions, or every one *caller* may see, by id."""
    stmt = select(TsReaction).order_by(col(TsReaction.id))
    if name is not None:
        return session.exec(stmt.where(TsReaction.project_name == name)).all()
    reactions = session.exec(stmt).all()
    visible = {p for p in {r.project_name for r in reactions} if may_see_project(session, caller, p)}
    return [r for r in reactions if r.project_name in visible]


def _reactions_listed(session, caller, name, status, type, limit, offset):
    """TS reactions (of a project, else all *caller* may see) with stage, status, flag, NEB level and barriers."""
    return _page(reaction_rows(session, _visible_reactions(session, caller, name)), limit, offset)


def _headers(session, caller, name, status, type, limit, offset):
    """Stored ORCA headers of kind *type* (any kind if None); deleted ones only for admin with status="all"."""
    if status not in (None, "all"):
        raise Refused("headers take status 'all' only.")
    stmt = select(ComputationHeader).order_by(col(ComputationHeader.id).desc())
    if not (status == "all" and caller.is_admin):
        stmt = stmt.where(ComputationHeader.deleted == False)  # noqa: E712
    if type:
        stmt = stmt.where(ComputationHeader.kind == type)
    return _page([{
        "id": h.id, "label": (h.description or f"Header #{h.id}")[:80], "description": h.description, "kind": h.kind,
        "validated": h.validated, "deleted": h.deleted, "text": h.header_text,
        "legacy": is_legacy_header(h.header_text, h.kind),
    } for h in session.exec(stmt).all()], limit, offset)


# The filters each kind takes.
_FILTERS = {"projects": set(), "molecules": {"project"}, "tasks": {"project", "status", "type"},
            "jobs": {"project", "status", "task_id"}, "queue": {"project"}, "failed_submissions": {"project"},
            "operations": {"project"}, "reactions": {"project"}, "headers": {"status", "type"}}
_SEARCHES = {"projects": _projects, "molecules": _molecules, "tasks": _tasks, "jobs": _jobs, "queue": _queue,
             "failed_submissions": _failed_submissions, "operations": _operations, "reactions": _reactions_listed,
             "headers": _headers}


# ======================================================================
# results
# ======================================================================

# The arguments each view takes.
_RESULT_ARGS = {"conformers": {"molecule_id", "task_id"}, "energies": set(), "densities": set(),
                "state_analysis": set(), "photophysics": {"molecule_id"}, "methods": set(),
                "file": {"task_id", "file", "reaction_id", "operation_id"}}
ResultView = Literal["conformers", "energies", "densities", "state_analysis", "photophysics", "methods", "file"]
FileKind = Literal["out", "xyz", "eldens", "spindens", "mep", "irc", "interp"]


def results(caller: Identity, project: str, view: ResultView, *, molecule_id: Optional[int] = None,
            task_id: Optional[int] = None, file: Optional[FileKind] = None, reaction_id: Optional[int] = None,
            operation_id: Optional[int] = None) -> dict:
    """conformers: the Result of every successful task (of *molecule_id*/*task_id* if given); energies, densities,
    state_analysis, photophysics (of *molecule_id* if given), methods: the dashboard's payloads;
    file: ``{"path", "filename", "bytes"}`` of task *task_id*'s *file* (out, xyz, eldens, spindens; a density cube
    is built first if needed), of reaction *reaction_id*'s *file* (out, mep, irc, interp; of host task *task_id* if
    given, else the one its results report) or of export *operation_id*'s file; ``path`` is absolute on the server
    (an MCP tool should send the content, not the path)."""
    if view not in _RESULT_ARGS:
        raise Refused(f"view must be one of: {', '.join(_RESULT_ARGS)}.")
    extra = ({k for k, v in (("molecule_id", molecule_id), ("task_id", task_id), ("file", file),
                             ("reaction_id", reaction_id), ("operation_id", operation_id)) if v is not None}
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
        payload = spectroscopy.analyze_spectra(name, molecule_id=molecule_id, settings=settings)
        with get_session() as session:
            methods = {m.get("state_id"): _method(session, state) for m in payload.get("molecules", [])
                       if (state := session.get(MoleculeState, m.get("state_id") or 0)) is not None}
        # A copy: the project payload is cached.
        return {**payload, "molecules": [{**m, "method": methods.get(m.get("state_id"))}
                                         for m in payload.get("molecules", [])]}
    if view == "methods":
        with get_session() as session:
            return project_methods(session, settings, name)
    if operation_id is not None and task_id is None and reaction_id is None and file is None:
        return _operation_file(caller, name, operation_id)
    if reaction_id is not None and operation_id is None and file in REACTION_FILES:
        return _reaction_file(caller, name, reaction_id, file, task_id)
    if reaction_id is None and operation_id is None and task_id is not None and file in densities.KINDS:
        return _cube(name, task_id, file)
    if reaction_id is None and operation_id is None and task_id is not None and file in _TASK_FILES:
        return _task_file(name, task_id, file)
    raise Refused(f"No results view {view!r} with file={file!r}, task_id={task_id!r}, reaction_id={reaction_id!r} "
                  f"and operation_id={operation_id!r}.")


def _project_tasks(session, name: str, task_types, *extra, statuses=(TaskStatus.successful,)):
    """``(id, task_type, state_id, depends_on_task_id)`` of one project's tasks of *task_types* in *statuses*."""
    return session.exec(
        select(ComputationTask.id, ComputationTask.task_type, ComputationTask.state_id,
               ComputationTask.depends_on_task_id)
        .join(MoleculeState, ComputationTask.state_id == MoleculeState.id)
        .join(Molecule, MoleculeState.molecule_id == Molecule.id)
        .where(Molecule.project_name == name, species(), col(ComputationTask.status).in_(list(statuses)),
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
                if not stored.same_job(row, job):
                    continue
                task, record = tasks[job.task_id], json.loads(row.data_json)
                exclusion = (stored.record_exclusion(record, session.get(MoleculeState, task.state_id))
                             if task.task_type == TaskType.optimization else None)
                out.append(schemas.Result(
                    task_id=task.id, job_id=job.id, parser_version=row.parser_version, orca_version=job.orca_version,
                    energy_eh=record.pop("energy", None), g_minus_e_el_eh=record.pop("free_energy_correction", None),
                    observables=record, exclusion=exclusion, retry_actions=stored.retry_actions(job),
                ).model_dump(mode="json"))
    return out


def _energies(name: str) -> dict:
    """E (Eh) of every successful singlepoint but NMR and UV/Vis, with its molecule, SMILES, state and type; the
    relaxed one (type singlepoint) also G = E + G-E(el).

    G-E(el) is the raw ORCA correction of the successful optimisation the singlepoint depends on (no
    quasi-RRHO), as the extractor uses it; no correction, no G. Any re-parse waits until the session is closed.
    """
    with get_session() as session:
        sps = _project_tasks(session, name, densities.SP_TYPES - {TaskType.singlepoint_nmr, TaskType.singlepoint_uvvis})
        opts = {t.id for t in _project_tasks(session, name, [TaskType.optimization])}
        parents = {t.depends_on_task_id for t in sps if t.task_type == TaskType.singlepoint} & opts
        energies, pending = stored.stored_values(session, {t.id: t.task_type.value for t in sps}, ("energy",))
        states = {state.id: (state.molecule_id, smiles, state.description, _method(session, state))
                  for state, smiles in session.exec(
                      select(MoleculeState, Molecule.smiles).join(Molecule, MoleculeState.molecule_id == Molecule.id)
                      .where(col(MoleculeState.id).in_({t.state_id for t in sps}))).all()}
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
        molecule_id, smiles, state, method = states[t.state_id]
        out[t.id] = {"molecule_id": molecule_id, "smiles": smiles, "state": state, "type": t.task_type.value,
                     "method": method,
                     "energy": energy, "gibbs": energy + correction if correction is not None else None}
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
    """The .out of a successful optimisation, singlepoint or conformer search (a failed one's from its latest
    job), the optimised .xyz or a conformer search's ensemble .xyz, from its latest successful job.

    Named ``mol<id>_<state>_conf<k>_<stem>`` (``mol<id>_<state>_confsearch[_ensemble]``), as in the export tree
    (``<state>__state<id>`` when shared).
    """
    with get_session() as session:
        failed = (TaskStatus.failed,) if kind == "out" else ()
        types = densities.SP_TYPES | {TaskType.optimization, TaskType.confsearch}
        task = next(iter(_project_tasks(session, name, types, ComputationTask.id == task_id,
                                        statuses=(TaskStatus.successful, *failed))), None)
        if task is None:
            what = "successful or failed" if failed else "successful"
            raise Refused(f"No {what} optimisation, singlepoint or conformer search {task_id} in {name}.", 404)
        if kind == "xyz" and task.task_type not in (TaskType.optimization, TaskType.confsearch):
            raise Refused("Only an optimisation or a conformer search has an output geometry.", 404)
        state = session.get(MoleculeState, task.state_id)
        shared = stored.shared_descriptions(session.exec(
            select(MoleculeState).where(MoleculeState.molecule_id == state.molecule_id)).all())
        numbers = stored.conformer_numbers(session.exec(select(ComputationTask).where(
            ComputationTask.state_id == task.state_id, ComputationTask.task_type == TaskType.optimization)).all())
        ran = select(ComputationJob).where(ComputationJob.task_id == task.id, col(ComputationJob.job_path).is_not(None))
        job = stored.latest_successful_job(session, task.id) \
            if session.get(ComputationTask, task.id).status == TaskStatus.successful else session.exec(
                ran.order_by(col(ComputationJob.attempt).desc(), col(ComputationJob.id).desc())).first()

    opt_id = task.id if task.task_type == TaskType.optimization else task.depends_on_task_id
    label = re.sub(r"[^A-Za-z0-9._-]+", "_", state.description or "state")
    if (state.molecule_id, state.description) in shared:
        label = f"{label}__state{state.id}"
    confsearch = task.task_type == TaskType.confsearch
    source = _ENSEMBLE if confsearch and kind == "xyz" else _TASK_FILES[kind]
    job_dir = Path(job.job_path) if job is not None and job.job_path else None
    path = job_dir / source if job_dir is not None else None
    if path is None or not path.is_file() or path.resolve().parent != job_dir.resolve():
        raise Refused(f"The {kind} file is no longer on disk.", 404)
    if confsearch:
        return _found(path, f"mol{state.molecule_id}_{label}_confsearch{'_ensemble' if kind == 'xyz' else ''}.{kind}")
    return _found(path, f"mol{state.molecule_id}_{label}_conf{numbers.get(opt_id, 0)}_"
                        f"{TREE_STEMS[task.task_type.value]}.{kind}")


def _reaction_task(session, reaction: TsReaction, kind: str, task_id: Optional[int]):
    """The host task whose job folder serves *kind*: *task_id*, else the one the results report."""
    state = ts_engine.host_state(session, reaction)
    tasks = {t.id: (t, i) for t, i in ts_engine.host_tasks(session, state)} if state is not None else {}
    if task_id is not None:
        return tasks.get(task_id, (None,))[0]
    payload = reaction_payload(reaction)
    if kind == "out":
        reported = next((c for c in payload.get("conformers", []) if c.get("reported")), None)
        wanted = reported["ts_opt_task_id"] if reported else None
        types = (TaskType.ts_opt,)
    elif kind == "irc":
        wanted, types = (payload.get("irc") or {}).get("task_id"), (TaskType.ts_irc,)
    else:
        wanted, types = (payload.get("neb") or {}).get("task_id"), (TaskType.ts_neb,)
    if wanted in tasks:
        return tasks[wanted][0]
    settled = [t for t, _ in tasks.values() if t.task_type in types
               and t.status in (TaskStatus.successful, TaskStatus.failed)]
    return max(settled, key=lambda t: (t.status == TaskStatus.successful, t.id), default=None)


def _reaction_file(caller: Identity, name: str, reaction_id: int, kind: str, task_id: Optional[int]) -> dict:
    with get_session() as session:
        reaction = reaction_of(session, caller, reaction_id, name)
        task = _reaction_task(session, reaction, kind, task_id)
        job = ts_results.export_job(session, task) if task is not None else None
    if task is None:
        raise Refused(f"The reaction has no task with an {kind} file.", 404)
    job_dir = Path(job.job_path) if job is not None and job.job_path else None
    path = job_dir / REACTION_FILES[kind] if job_dir is not None else None
    if path is None or not path.is_file() or path.resolve().parent != job_dir.resolve():
        raise Refused(f"The {kind} file is no longer on disk.", 404)
    return _found(path, f"ts{reaction_id}_task{task.id}_{REACTION_FILES[kind]}")


def _operation_file(caller: Identity, name: str, operation_id: int) -> dict:
    """The one file a successful csv, json, xlsx, photophysics or reactivity export of *name* produced; a files
    export's tree (``tree``: True), downloaded as ``<stem>_files.zip`` (``bytes`` None)."""
    job = _operation(caller, operation_id)
    if job["qualified_name"] != name:
        raise Refused(f"Job {operation_id} not found; search kind operations (with project) lists them.", 404)
    result = job["result"] or {}
    if job["status"] != "successful":
        raise Refused(f"Job {operation_id} is {job['status']}, not successful.", 409)
    tree = job["kind"] == ProjectJobKind.export_files.value
    if not (result.get("downloadable") or tree) or not result.get("path"):
        raise Refused("This job did not produce a single downloadable file.")
    path = Path(result["path"])
    if not path.resolve().is_relative_to(get_active_settings().export_data_path.resolve()):
        logger.error("Job %d names a file outside the export root: %s", operation_id, path)
        raise Refused("The produced file is not in the export folder.", 404)
    if tree:
        if not path.is_dir():
            raise Refused("The exported tree is no longer on disk.", 404)
        return {"path": str(path), "filename": f"{paths.project_file_stem(name)}_files.zip", "bytes": None,
                "tree": True}
    if not path.is_file():
        raise Refused("The produced file is no longer on disk.", 404)
    return _found(path, path.name)


# ======================================================================
# submit
# ======================================================================


def submit(caller: Identity, spec: Submission, *, dry_run: bool = False, atomic: bool = False) -> dict:
    """Queue molecules (``smiles`` or ``smiles_list``), an Extend of the project's molecules (``extend``: all, or
    ``smiles_list``) or TS reactions (``reactions``, all or none); *dry_run* checks and plans, writing nothing.

    ``{"project", "dry_run", "queued": [{"queue_id", "molecule_id", "smiles", "time_created"}], "rejected":
    [{"smiles", "detail", "code"}], "skipped": [{"smiles", "reason"}] (Extend), "reactions": [ids], "validation":
    {smiles: SMILES check}}``; a TS dry run's ``reactions`` are the planned ``{"id": None, "reaction",
    "multiplicity", "reactants", "products"}``. ``method`` (new molecules): the headers, Advanced settings and ORCA
    version they run at, which of them came from the project (the rest: named, or the defaults) and warnings.
    ``validation`` is keyed by SMILES, so a repeated line has one entry. A lone ``smiles`` is refused whole, with its
    ``validation``; *atomic* refuses the whole batch, with ``rejected`` and ``validation``, when any line is.
    Priority other than 10 is admin's.
    """
    if spec.reactions and (spec.extend or spec.smiles or spec.smiles_list):
        raise Refused("reactions take no smiles, smiles_list or extend.")
    out = {"project": None, "dry_run": dry_run, "queued": [], "rejected": [], "skipped": [], "reactions": [],
           "validation": {}, "method": None}
    if spec.reactions:
        out["project"] = name = project_name(caller, spec.project)
        with get_session() as session:
            out["reactions"] = ts_ops.create_reactions(
                session, get_active_settings(), name, [r.model_dump() for r in spec.reactions], dry_run)
    elif spec.extend:
        _extend(caller, spec, dry_run, atomic, out)
    else:
        _molecules_submitted(caller, spec, dry_run, atomic, out)
    return out


def _shown(smiles: str) -> str:
    """A refused SMILES as a reply names it; an over-long one cut short."""
    return smiles[:120] if len(smiles) > MAX_SMILES_LEN else smiles


def submit_defaults(caller: Identity, project: str) -> dict:
    """What a Submit naming no header, Advanced setting or ORCA version runs at in *project* (bare: the caller's)."""
    spec = Submission(project=project)
    with get_session() as session:
        name = target_project(caller.username, spec)
        return {"project": name, **submission_settings(session, spec, name)[3]}


def _molecules_submitted(caller: Identity, spec: Submission, dry_run: bool, atomic: bool, out: dict) -> None:
    single = not spec.smiles_list
    if single and not spec.smiles:
        raise SubmissionRefused("smiles_list is empty; nothing to queue.", code="invalid_request")
    check_options(spec, caller.is_admin)
    with get_session() as session:
        if accounts.get_user_by_username(session, caller.username) is None:
            raise Refused(f"No user named {caller.username!r}.", 404)
        check_header_access(session, caller.is_admin, spec)
        out["project"] = project = target_project(caller.username, spec)
        if not single:
            check_nbo(spec)  # refuses the whole batch
        headers, advanced, orca_version, out["method"] = submission_settings(session, spec, project)
        if single:
            # A lone SMILES is refused for itself before the NBO check, which then names it
            # (check_molecule below validates it again).
            detail, check = reject_reason(spec, spec.smiles, headers, advanced, orca_version)
            if detail is not None:
                raise SubmissionRefused(detail, code=rejection_code(check), validation=check)
            try:
                check_nbo(spec)
            except SubmissionRefused as exc:
                exc.extra["validation"] = check
                raise
        accepted = []
        queue = categories.queued_by_smiles(session, project)
        for smiles in spec.smiles_list or [spec.smiles]:
            try:
                out["validation"][smiles] = check_molecule(session, spec, smiles, project, headers, advanced,
                                                           orca_version, queue)
            except SubmissionRefused as exc:
                if single:
                    raise
                out["validation"][smiles] = exc.extra["validation"]
                out["rejected"].append({"smiles": _shown(smiles), "detail": exc.detail, "code": exc.code})
                continue
            accepted.append((smiles, new_entrypoint(spec, smiles, project, caller.username, headers, advanced,
                                                    orca_version)))
        _queue_accepted(session, project, accepted, dry_run, atomic, out, owner=caller.username)


def _queue_accepted(session, project: str, accepted: list, dry_run: bool, atomic: bool, out: dict,
                    owner: Optional[str] = None) -> None:
    if atomic and out["rejected"]:
        n, total = len(out["rejected"]), len(accepted) + len(out["rejected"]) + len(out["skipped"])
        raise SubmissionRefused(f"Nothing queued: {n} of {total} refused.", code=out["rejected"][0]["code"],
                                rejected=out["rejected"], validation=out["validation"])
    if dry_run:
        project_jobs.refuse_while_busy(session, project)
    else:
        # Added only now: an add inside the loop autoflushes on the next query and holds the write lock.
        queue_entries(session, project, [entry for _, entry in accepted], owner=owner)
    # Queue entries, not molecules: the controller makes the molecule when it expands the entry.
    out["queued"] = [{"queue_id": entry.id, "molecule_id": None, "smiles": smiles,
                      "time_created": None if dry_run else _iso(entry.time_created)} for smiles, entry in accepted]


# Extend's states, with their SubmitRequest flag.
_EXTEND_STATES = (("T1", "request_t1"), ("ox", "request_ox"), ("red", "request_red"))
# Stage flags an Extend sets only when the request names them; else each molecule keeps its S0's.
_EXTEND_STAGES = ("request_singlepoint", "request_singlepoint_vertical_excitations")
# What to do when a project cannot be extended, by whether it has live molecules.
_EXTEND_INSTEAD = {False: "Submit the molecules without extend instead.",
                   True: "Submit the molecules into a new project instead."}
_HAS_ALL, _QUEUED, _REPEATED = ("it already has everything requested", "an Extend already queued covers it",
                                "listed twice")


def _extend(caller: Identity, spec: Submission, dry_run: bool, atomic: bool, out: dict) -> None:
    """Each molecule gains only what it lacks, under the project's own headers."""
    out["project"] = name = project_name(caller, spec.project)
    check_options(spec, caller.is_admin)
    if spec.advanced is not None:
        raise SubmissionRefused("An extension runs at the project's own Advanced settings; send no advanced.")
    if spec.orca_version is not None:
        raise SubmissionRefused("An extension runs on each molecule's own ORCA version; send no orca_version.")
    explicit = {key: getattr(spec, key) for key in _EXTEND_STAGES if key in spec.model_fields_set}
    with get_session() as session:
        scope = _extend_scope(session, name)
        if not scope["extendable"]:
            raise SubmissionRefused(f"{scope['reason']} {_EXTEND_INSTEAD[bool(scope['molecules'])]} "
                                    f"{see('guide/submitting.md#extend-a-project')}", code="conflict")
        # A user, or the operator acting for one, as the processor judges the entrypoint's author.
        by_user = not caller.is_admin or entrypoint_processor.submitted_by_user(session, caller.username)
        if by_user and any(h and session.get(ComputationHeader, h["id"]).deleted for h in scope["headers"].values()):
            raise SubmissionRefused(entrypoint_processor.EXTEND_DELETED_HEADER)
        headers = tuple(h["text"] if h else None for h in (scope["headers"][k] for k in
                                                            ("confsearch", "optimization", "singlepoint")))
        advanced = scope["advanced"]
        wanted = categories.requested(category_flags(spec))
        states = {d for d, flag in _EXTEND_STATES if getattr(spec, flag)}
        known = set(scope["smiles"])
        accepted, gains = [], []
        for smiles in spec.smiles_list or scope["smiles"]:
            detail, check = reject_reason(spec, smiles, headers, advanced)
            if detail is None and check["canonical"] in known:
                # Categories are judged at the stages the molecule will have.
                s0 = _s0_metadata(session, name, check["canonical"])
                stages = {**{key: categories.request_flag(s0, key) for key in _EXTEND_STAGES}, **explicit}
                detail = categories.rejection(check, category_flags(spec.model_copy(update=stages)),
                                              headers[1], headers[2], advanced, versions.of(s0))
            out["validation"][smiles], code = check, rejection_code(check)
            if detail is None and check["canonical"] not in known:
                detail, code = (f"{smiles} is not an unarchived molecule of {name}; submit it without extend "
                                "first."), "not_found"
            added: set = set()
            if detail is None:
                (detail, added), code = categories.extension(session, name, check["canonical"], wanted), "conflict"
            if detail is not None:
                out["rejected"].append({"smiles": _shown(smiles), "detail": detail, "code": code})
                continue
            singlepoints = explicit.get("request_singlepoint") is True \
                and not _s0_stages(session, name, check["canonical"])["request_singlepoint"]
            reason = (_REPEATED if any(e.smiles == check["canonical"] for _, e in accepted)
                      else _HAS_ALL if not (added or singlepoints)
                      and states <= _state_descriptions(session, name, check["canonical"])
                      else _QUEUED if _extend_waiting(session, name, check["canonical"], added, states, singlepoints)
                      else None)
            if reason:
                out["skipped"].append({"smiles": smiles, "reason": reason})
                continue
            entry = new_entrypoint(spec, check["canonical"], name, caller.username, headers, advanced)
            metadata = {k: v for k, v in json.loads(entry.request_metadata).items()
                        if k not in _EXTEND_STAGES or k in explicit}
            entry.request_metadata = json.dumps({**metadata, "extend": True}, allow_nan=False)
            accepted.append((smiles, entry))
            gains.append({"adds": {
                "states": sorted(states - _state_descriptions(session, name, check["canonical"])),
                "categories": sorted(categories.LABELS[key] for key in added), "singlepoints": singlepoints},
                "kept_tasks": _task_count(session, name, check["canonical"]),
                "molecule_id": _molecule_id(session, name, check["canonical"])})
        _queue_accepted(session, name, accepted, dry_run, atomic, out)
        # What each molecule gains; its existing tasks are never rerun.
        for queued, gained in zip(out["queued"], gains):
            queued.update(gained)


def _s0_metadata(session, project: str, canonical: str) -> dict:
    """The metadata of *canonical*'s first S0 state in *project*."""
    return state_metadata(session.exec(
        select(MoleculeState).join(Molecule, Molecule.id == MoleculeState.molecule_id).where(
            Molecule.project_name == project, species(), Molecule.smiles == canonical,
            MoleculeState.description == "S0").order_by(col(MoleculeState.id))
    ).first())


def _s0_stages(session, project: str, canonical: str) -> dict:
    """The stage flags of *canonical*'s first S0 state in *project*."""
    metadata = _s0_metadata(session, project, canonical)
    return {key: categories.request_flag(metadata, key) for key in _EXTEND_STAGES}


def _extend_waiting(session, project: str, canonical: str, added: set, states: set, singlepoints: bool) -> bool:
    """Whether an unprocessed extend entrypoint of *project* already covers *added*, *states* and *singlepoints*."""
    for entry in session.exec(select(CalculationEntrypoint).where(
        CalculationEntrypoint.smiles == canonical, col(CalculationEntrypoint.time_started).is_(None),
        entry_project_column() == project,
    )).all():
        metadata = json.loads(entry.request_metadata)
        have = {d for d, _ in _EXTEND_STATES if metadata.get(f"request_{d}")}
        if metadata.get("extend") and added <= categories.requested(metadata) and states <= have \
                and (not singlepoints or metadata.get("request_singlepoint") is True):
            return True
    return False


def _molecule_id(session, project: str, canonical: str) -> Optional[int]:
    """The id of *canonical* in *project*."""
    return session.exec(select(Molecule.id).where(Molecule.project_name == project, species(),
                                                  Molecule.smiles == canonical)).first()


def _task_count(session, project: str, canonical: str) -> int:
    """The tasks *canonical* already has in *project*."""
    return session.exec(
        select(func.count()).select_from(ComputationTask).join(MoleculeState).join(Molecule)
        .where(Molecule.project_name == project, species(), Molecule.smiles == canonical)).one()


def _state_descriptions(session, project: str, canonical: str) -> set[str]:
    """The state descriptions *canonical* already has in *project*."""
    return set(session.exec(
        select(MoleculeState.description).join(Molecule, Molecule.id == MoleculeState.molecule_id)
        .where(Molecule.project_name == project, species(), Molecule.smiles == canonical)
    ).all())


# ======================================================================
# export
# ======================================================================

# Format -> the Operation that writes it; xlsx is the state-analysis workbook, photophysics and reactivity are
# workbook + JSON, the rest come off the PipelineExtractor.
_EXPORT_KINDS = {"csv": ProjectJobKind.export_csv, "json": ProjectJobKind.export_json,
                 "files": ProjectJobKind.export_files, "xlsx": ProjectJobKind.export_xlsx,
                 "photophysics": ProjectJobKind.export_photophysics, "reactivity": ProjectJobKind.export_reactivity}
# Built from the frozen archive copies, so an archived project still exports them.
_FROM_ARCHIVE = (ProjectJobKind.export_xlsx, ProjectJobKind.export_photophysics)


def export(caller: Identity, project: str,
           format: Literal["csv", "json", "files", "xlsx", "photophysics", "reactivity"] = "csv", *,
           all_conformers: bool = False, keep_gbw: bool = False, archive: bool = False, confirm: Optional[str] = None,
           wait: bool = False, output: Optional[str] = None) -> dict:
    """Start an Operation writing *format* into ``<export_data>/<owner>/<project>/``; *archive* is Export and Delete
    instead (``confirm`` = the qualified name), which also deletes the project's comp_data.

    Returns the Operation as ``project_jobs.serialize`` gives it. *wait* runs it in this process and returns it
    finished and unrecorded (id None); only then may *output* name the csv/json file or the files root, and an
    archive is refused while a controller runs or anything of the project is in flight. An in-process run records
    no Operation, so another process on the database does not see the project busy: an MCP archive should run in
    the background. *wait* and *output* (a server path) are admin's.
    """
    kind = ProjectJobKind.archive if archive else _EXPORT_KINDS.get(format)
    if kind is None:
        raise Refused(f"Unknown format {format!r}")
    if output is not None and not (wait and kind in (ProjectJobKind.export_csv, ProjectJobKind.export_json,
                                                     ProjectJobKind.export_files)):
        raise Refused("output names the file of a csv or json export, or the root of a files export, with wait.")
    if wait or output is not None:
        require_admin(caller)
    name = project_name(caller, project)
    if archive:
        if confirm != name:
            raise confirmation_mismatch(name, confirm)
        if admin_ops.is_protected(name):
            raise Refused(f"Project {name!r} is protected and cannot be archived.", 409)
    with get_session() as session:
        project_jobs.assert_no_active_job(session, name)
        archived = project_is_archived(session, name)
    # In this process an empty project exports nothing; a background job needs molecules.
    if archived is None and not wait:
        raise Refused(f"Project {name!r} has no molecules", 404)
    if archived and archive:
        raise Refused(f"Project {name!r} is already archived.", 409)
    if archived and kind not in _FROM_ARCHIVE:
        raise Refused(f"Project {name!r} is archived — source files are no longer on disk.", 409)
    params = {} if kind == ProjectJobKind.export_xlsx else {
        "all_conformers": all_conformers,
        **({"keep_gbw": keep_gbw} if kind in (ProjectJobKind.export_files, ProjectJobKind.archive) else {}),
        **({"output": output} if output is not None else {}),
    }
    settings = get_active_settings()
    if not wait:
        return project_jobs.start_job(owner_id=caller.user_id, qualified_name=name, kind=kind, params=params,
                                      settings=settings)
    if archive and lock_path(settings).exists():
        raise Refused(f"{lock_path(settings)} exists: stop the controller first, or archive without wait, "
                      "which holds the project and waits for its jobs.", 409)
    if archive and (busy := _in_flight(name)):
        raise Refused(f"Project {name!r} has {busy} task(s) or job(s) in flight; archive it once they finish.", 409)
    started, result, error = datetime.now(timezone.utc), None, None
    try:
        result = project_jobs.execute(kind, name, params, settings)
    except Exception as exc:  # noqa: BLE001 - a failed Operation, as in the background
        logger.exception("%s of %r failed", kind.value, name)
        error = f"{type(exc).__name__}: {exc}"
    return {"id": None, "qualified_name": name, "owner_id": caller.user_id, "kind": kind.value,
            "status": "failed" if error else "successful", "params": params, "result": result, "error": error,
            "created_at": _iso(started), "started_at": _iso(started), "finished_at": _iso(datetime.now(timezone.utc))}


def _in_flight(name: str) -> int:
    """*name*'s unfinished tasks plus its unjudged jobs."""
    with get_session() as session:
        tasks = session.exec(select(func.count()).select_from(ComputationTask).where(
            col(ComputationTask.id).in_(_task_ids(name)), col(ComputationTask.status).in_(_OPEN))).one()
        jobs = session.exec(select(func.count()).select_from(ComputationJob).where(
            col(ComputationJob.task_id).in_(_task_ids(name)), col(ComputationJob.success).is_(None))).one()
    return tasks + jobs


# ======================================================================
# rerun
# ======================================================================


def rerun(caller: Identity, *, task_id: Optional[int] = None, project: Optional[str] = None,
          reaction_id: Optional[int] = None, all_projects: bool = False, force: bool = False,
          dry_run: bool = False) -> dict:
    """task_id: a failed task back to created (*force*: any task, deleting its jobs and what was built on them).
    reaction_id: a failed reaction restarted at its failed stage (of *project* when given). project, or
    *all_projects*: every failed task of it, or of all, but those in SLURM, blocked or of a reaction. Tasks are
    admin's.

    ``{"dry_run", "reset": [ids], "skipped": {"in_slurm", "blocked", "ts"}, "deleted": {...}}``;
    *dry_run* writes nothing.
    """
    if task_id is not None and (project is not None or reaction_id is not None):
        raise Refused("task_id takes no project or reaction_id.")
    if force and task_id is None:
        raise Refused("force is for a task_id.")
    if all_projects != (task_id is None and project is None and reaction_id is None):
        raise Refused("Give task_id, project, reaction_id or all_projects=True (alone).")
    out = {"dry_run": dry_run, "reset": [], "skipped": {"in_slurm": 0, "blocked": 0, "ts": 0}, "deleted": {}}
    if reaction_id is not None:
        name = project_name(caller, project) if project is not None else None
        with project_jobs.creation_lock(), get_session() as session:
            reaction = reaction_of(session, caller, reaction_id, name)
            ts_ops.refuse_write(session, reaction.project_name)
            stage = reaction.stage
            # The checks need the rows flushed, so a dry run holds the same locks and rolls back.
            ts_ops.retry_reaction(session, reaction)
            if not dry_run:
                session.commit()
                logger.info("Reaction %d restarted at %s", reaction_id, stage)
        out["reset"] = [reaction_id]
        return out
    require_admin(caller)
    if task_id is not None:
        _rerun_task(task_id, force, dry_run, out)
        return out
    name = project_name(caller, project) if project is not None else None
    now = datetime.now(timezone.utc)
    with get_session() as session:
        if not dry_run:
            admin_ops.begin_write(session)
        failed = session.exec(select(ComputationTask).where(
            ComputationTask.status == TaskStatus.failed,
            *([col(ComputationTask.id).in_(_task_ids(name))] if name else []))).all()
        busy = {j.task_id for j in admin_ops.unsettled_jobs(session, [t.id for t in failed])}
        out["skipped"]["in_slurm"] = len(busy)
        # A dry run's changes stay in the session (no flush, no write lock) and are rolled back.
        with session.no_autoflush:
            for task in failed:
                if task.id in busy:
                    continue
                if task.task_type.value.startswith("ts_"):
                    out["skipped"]["ts"] += 1
                elif admin_ops.rerun_blocker(session, task):
                    out["skipped"]["blocked"] += 1
                else:
                    admin_ops.requeue_task(session, task, now)
                    out["reset"].append(task.id)
        if not dry_run:
            session.commit()
    return out


def _rerun_task(task_id: int, force: bool, dry_run: bool, out: dict) -> None:
    with get_session() as session:
        if not dry_run:
            admin_ops.begin_write(session)
        task = session.get(ComputationTask, task_id)
        if task is None:
            raise Refused(f"Task #{task_id} not found; search kind tasks lists their ids.", 404)
        if force:
            out["deleted"] = admin_ops.rerun_task(session, task, get_active_settings().comp_data_path, dry_run)
        elif task.status != TaskStatus.failed:
            raise Refused(f"Task #{task_id} is {task.status.value}, not failed; force re-runs it and deletes every "
                          "task built on its results.", 409)
        elif blocker := admin_ops.rerun_blocker(session, task):
            raise blocker
        elif unsettled := admin_ops.unsettled_jobs(session, [task_id]):
            raise Refused(f"{admin_ops.describe_jobs(unsettled)} in SLURM or not yet judged; "
                          "try again after the controller's next tick.", 409)
        elif not dry_run:
            admin_ops.requeue_task(session, task, datetime.now(timezone.utc))
            session.commit()
    out["reset"] = [task_id]
    logger.info("Task #%d reset to created%s%s", task_id, " (forced)" if force else "", " (dry run)" if dry_run else "")


# ======================================================================
# cancel
# ======================================================================


def _cancel_unfinished(caller: Identity, project: str, confirm: Optional[str], dry_run: bool, settings) -> dict:
    """The molecules of *project* with work still open, deleted together under one confirm."""
    name = project_name(caller, project)
    phrase = f"unfinished in {name}"
    molecules = [{"id": m["id"], "smiles": m["smiles"]} for m in _project(name)["molecules"] if not m["done"]]
    out = {"project": name, "molecules": molecules, "confirm": phrase, "dry_run": dry_run}
    if dry_run:
        return out
    if confirm != phrase:
        raise confirmation_mismatch(phrase, confirm)
    with admin_ops.exclusive(f"wipe of the unfinished molecules of {name!r}"), project_jobs.wiping(name):
        for molecule in molecules:
            with get_session() as session:
                wiped = admin_ops.wipe_molecule(session, molecule["id"], settings.comp_data_path,
                                                scheduler=admin_ops.admin_scheduler(settings))
            molecule.update({"deleted": True, **{k: wiped[k] for k in (
                "rows", "jobs_cancelled", "scancel_warning", "bytes_freed", "freed_human")}})
    return {**out, "jobs_cancelled": sum(m["jobs_cancelled"] for m in molecules),
            "bytes_freed": sum(m["bytes_freed"] or 0 for m in molecules)}


def cancel(caller: Identity, *, molecule_id: Optional[int] = None, project: Optional[str] = None,
           reaction_id: Optional[int] = None, confirm: Optional[str] = None, dry_run: bool = True,
           delete_exports: bool = False, unfinished: bool = False) -> dict:
    """Delete a molecule (``confirm`` = its SMILES), a project (its qualified name; *delete_exports* also its export
    folder), a project's *unfinished* molecules (``unfinished in <project>``) or a reaction with its host molecule
    (its reaction SMILES; of *project* when given): rows, SLURM jobs and files. *dry_run*, the default, returns what
    would go and changes nothing. Irreversible."""
    if (molecule_id is not None) + (reaction_id is not None) + (project is not None and reaction_id is None) != 1:
        raise Refused("Give one of molecule_id, project or reaction_id (which takes a project).")
    if unfinished and (project is None or reaction_id is not None or delete_exports):
        raise Refused("unfinished takes a project alone.")
    settings = get_active_settings()
    comp = settings.comp_data_path
    if unfinished:
        return _cancel_unfinished(caller, project, confirm, dry_run, settings)
    if molecule_id is not None and dry_run:
        with get_session() as session:
            require_molecule(session, caller, molecule_id)
            preview = admin_ops.preview_molecule_wipe(session, molecule_id, comp)
        if preview is None:
            raise Refused(f"Molecule {molecule_id} not found; search kind molecules lists their ids.", 404)
        return preview
    if molecule_id is not None:
        with admin_ops.exclusive(f"wipe of molecule {molecule_id}"):
            with get_session() as session:
                molecule = require_molecule(session, caller, molecule_id)
                if confirm != molecule.smiles:
                    raise confirmation_mismatch(molecule.smiles, confirm)
            with project_jobs.wiping(molecule.project_name), get_session() as session:
                return admin_ops.wipe_molecule(session, molecule_id, comp,
                                               scheduler=admin_ops.admin_scheduler(settings))
    name = project_name(caller, project) if project is not None else None
    if reaction_id is None:
        if dry_run:
            with get_session() as session:
                return admin_ops.preview_project_wipe(session, name, comp, settings.export_data_path)
        if confirm != name:
            raise confirmation_mismatch(name, confirm)
        with admin_ops.exclusive(f"wipe of project {name!r}"), project_jobs.wiping(name), get_session() as session:
            return admin_ops.wipe_project(session, name, comp, settings.export_data_path,
                                          delete_exports=delete_exports, scheduler=admin_ops.admin_scheduler(settings))
    with get_session() as session:
        reaction = reaction_of(session, caller, reaction_id, name)
        name = reaction.project_name
        if dry_run:
            preview = admin_ops.preview_molecule_wipe(session, reaction.host_molecule_id, comp)
            if preview is None:
                raise Refused(f"No reaction {reaction_id} in {name}.", 404)
            return {"reaction_id": reaction_id, **preview}
    with admin_ops.exclusive(f"delete of reaction {reaction_id}"), project_jobs.wiping(name):
        with get_session() as session:
            reaction = reaction_of(session, caller, reaction_id, name)
            host = session.get(Molecule, reaction.host_molecule_id)
            if host is None:
                raise Refused(f"No reaction {reaction_id} in {name}.", 404)
            if confirm != host.smiles:
                raise confirmation_mismatch(host.smiles, confirm)
            if project_is_archived(session, name):
                raise Refused(f"project {name} is archived", 409)
        # The reaction row goes with its host molecule.
        with get_session() as session:
            wiped = admin_ops.wipe_molecule(session, host.id, comp, scheduler=admin_ops.admin_scheduler(settings))
    return {"reaction_id": reaction_id, "deleted": True, **{k: wiped[k] for k in (
        "rows", "comp_data_removed", "jobs_cancelled", "scancel_warning", "bytes_freed", "freed_human")}}
