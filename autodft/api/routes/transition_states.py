"""Transition-state reactions of a project: species, candidates, preview, create, list, detail, retry, delete, files.

Every route takes ``name: ProjectName``, so only the owner and admin reach it (others get 404, C4).
Writes answer 409 while the project is archived, wiped or has a background job.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Optional, Union

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlmodel import Session, col, func, select

from autodft.analysis import transition_states as ts_results
from autodft.api import admin_ops, project_jobs, ts_ops
from autodft.api.routes import admin as admin_routes
from autodft.api.routes.common import ProjectName, confirmation_error
from autodft.api.routes.projects import _ReadResponse, _while_reading
from autodft.config import get_active_settings
from autodft.db import get_session
from autodft.engine import transition_states as engine
from autodft.models import ComputationHeader, ComputationTask, Molecule, MoleculeState, TaskStatus, TaskType
from autodft.models.molecule import project_is_archived
from autodft.models.ts_reaction import TsReaction
from autodft.ts import endpoints, mapping, species

logger = logging.getLogger(__name__)

router = APIRouter()

_LIVE = ("created", "running")
POLICY = "all-or-nothing: the first refused reaction creates none"
WARN_OPEN_SHELL = "open-shell singlet side: barriers from restricted references are unreliable"
WARN_TRUNCATED = "the mapping scored only the first atom matches: equivalent H may be assigned arbitrarily"
WARN_NO_GXTB = "g-xTB lacks an element: the NEB runs at GFN2-xTB"
# kind -> file of the job folder; "xyz" is the reported TS from the cached results.
_FILES = {"out": "output.out", "mep": "input_MEP_trj.xyz", "irc": "input_IRC_Full_trj.xyz",
          "interp": ts_results.NEB_INTERP}


class ReactionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reactants: list[int] = Field(min_length=1, max_length=2)
    products: list[int] = Field(min_length=1, max_length=2)
    multiplicity: Optional[int] = None
    mapped_smiles: Optional[str] = Field(default=None, max_length=2000)


class ReactionsBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reactions: list[ReactionBody] = Field(min_length=1, max_length=200)


class DeleteBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirm: str


def _refused(exc: engine.ReactionRefused, **extra) -> JSONResponse:
    return JSONResponse(status_code=exc.status, content={"detail": exc.reason, **extra})


def _not_found(reaction_id: int, name: str) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": f"No reaction {reaction_id} in {name}."})


def hill(formula: Counter) -> str:
    """Hill-order formula text: C, H, then the rest alphabetically."""
    first = ["C", "H"] if formula.get("C") else []
    order = first + sorted(k for k in formula if k not in first)
    return "".join(f"{k}{formula[k] if formula[k] > 1 else ''}" for k in order if formula[k])


def _species(entry: dict) -> dict:
    return {"state_id": entry["state_id"], "molecule_id": entry["molecule_id"], "smiles": entry["smiles"],
            "description": entry["description"], "charge": entry["charge"], "multiplicity": entry["multiplicity"],
            "formula": hill(entry["formula"])}


def _family(entry: dict) -> str:
    return hashlib.sha1(json.dumps(entry["family_key"]).encode()).hexdigest()[:12]


def _header_label(session: Session, header_id: Optional[int]) -> Optional[str]:
    header = session.get(ComputationHeader, header_id) if header_id is not None else None
    if header is None:
        return None
    lines = [line.strip() for line in header.header_text.splitlines() if line.strip()]
    return header.description or (lines[0] if lines else None)


@router.get("/api/projects/{name}/ts/species")
def api_ts_species(name: ProjectName):
    """Pickable species grouped by method family (headers, Advanced settings, ORCA version); and why others are not."""
    with get_session() as session:
        found, skipped = species.species_report(session, name)
        groups: dict[str, dict] = {}
        for entry in found:
            group = groups.get(_family(entry))
            if group is None:
                ids = entry["family_key"][0]
                group = groups[_family(entry)] = {
                    "family": _family(entry), "orca_version": entry["orca_version"],
                    "headers": {stage: {"id": i, "label": _header_label(session, i)}
                                for stage, i in zip(("confsearch", "optimization", "singlepoint"), ids)},
                    "species": [],
                }
            group["species"].append(_species(entry))
    return {"families": list(groups.values()),
            "skipped": [{"state_id": state_id, "reason": reason} for state_id, reason in sorted(skipped.items())]}


def _state_ids(text: str) -> list[int]:
    return [int(part) for part in text.replace(" ", "").split(",") if part]


@router.get("/api/projects/{name}/ts/candidates")
def api_ts_candidates(name: ProjectName, reactants: str = Query(...)):
    """Product singles and pairs for the reactant states, with the TS multiplicities each allows (design 3.4)."""
    try:
        ids = _state_ids(reactants)
    except ValueError:
        return JSONResponse(status_code=400, content={"detail": "reactants must be state ids separated by commas"})
    if not 1 <= len(ids) <= 2:
        return JSONResponse(status_code=400, content={"detail": "pick one or two reactants"})
    with get_session() as session:
        found, skipped = species.species_report(session, name)
    entries = {e["state_id"]: e for e in found}
    for state_id in ids:
        if state_id not in entries:
            reason = skipped.get(state_id, f"not a species of project {name}")
            return JSONResponse(status_code=400, content={"detail": f"reactant state {state_id}: {reason}"})
    picked = [entries[i] for i in ids]
    versions = sorted({e["orca_version"] for e in picked})
    if len(versions) > 1:
        return JSONResponse(status_code=400, content={
            "detail": f"the species run on different ORCA versions ({' and '.join(versions)}); a reaction runs on one"})
    if len({e["family_key"] for e in picked}) > 1:
        return JSONResponse(status_code=400, content={
            "detail": "the species do not share one method family (headers and Advanced settings)"})
    formula = sum((e["formula"] for e in picked), Counter())
    if species.has_metal(formula):
        return JSONResponse(status_code=400, content={
            "detail": "reactions with a metal are not supported: bonds to metals are not perceived"})
    react_ms = [e["multiplicity"] for e in picked]
    singles, pairs = [], []
    for candidate in species.candidates(found, picked):
        prod_ms = [p["multiplicity"] for p in candidate.products]
        item = {"products": [_species(p) for p in candidate.products], "allowed": candidate.allowed,
                "default": candidate.allowed[0],
                "open_shell_singlet": 1 in candidate.allowed and (species.open_shell_singlet_warning(react_ms, 1)
                                                                  or species.open_shell_singlet_warning(prod_ms, 1))}
        (singles if len(candidate.products) == 1 else pairs).append(item)
    return {"reactants": [_species(e) for e in picked], "family": _family(picked[0]),
            "orca_version": versions[0], "formula": hill(formula), "charge": sum(e["charge"] for e in picked),
            "spin_set": sorted(int(2 * s) + 1 for s in species.spin_set(react_ms)),
            "singles": singles, "pairs": pairs}


def _bond_labels(symbols: list, bonds) -> list:
    return [{"atoms": [i, j], "label": f"{symbols[i]}{i + 1}-{symbols[j]}{j + 1}"} for i, j in bonds]


@router.post("/api/projects/{name}/ts/preview")
def api_ts_preview(name: ProjectName, body: ReactionBody):
    """The mapping, active bonds and endpoint geometries before g-xTB; writes nothing."""
    with get_session() as session:
        try:
            c = engine.check_reaction(session, name, body.reactants, body.products, body.multiplicity)
        except engine.ReactionRefused as exc:
            return _refused(exc)
    reactants, products = [e["xyz"] for e in c.reactants], [e["xyz"] for e in c.products]
    try:
        found = mapping.map_reaction(reactants, products, body.mapped_smiles)
    except (mapping.MappingError, endpoints.EndpointError) as exc:
        return JSONResponse(status_code=400, content={"detail": f"no mapping: {exc}"})
    try:
        ends = endpoints.build(reactants, products, found)
    except endpoints.EndpointError as exc:
        return JSONResponse(status_code=400, content={"detail": f"no endpoints: {exc}"})
    symbols = [s for xyz in reactants for s in ts_results._symbols(xyz)]
    warnings = []
    if found.truncated:
        warnings.append(WARN_TRUNCATED)
    if species.open_shell_singlet_warning(c.react_ms, c.multiplicity) \
            or species.open_shell_singlet_warning(c.prod_ms, c.multiplicity):
        warnings.append(WARN_OPEN_SHELL)
    gxtb = species.gxtb_covers(c.formula)
    if not gxtb:
        warnings.append(WARN_NO_GXTB)
    return {
        "kind": ends.kind, "formula": hill(c.formula), "charge": c.charge, "multiplicity": c.multiplicity,
        "allowed": c.allowed, "orca_version": c.orca_version, "neb_level": "gxtb" if gxtb else "gfn2",
        "reactants": [_species(e) for e in c.reactants], "products": [_species(e) for e in c.products],
        "symbols": symbols, "mapping": [int(m) for m in found.mapping],
        "formed": _bond_labels(symbols, found.formed), "broken": _bond_labels(symbols, found.broken),
        "n_matches": found.n_matches, "n_rearrangements": found.n_rearrangements, "truncated": found.truncated,
        "endpoints": {"reactant": ends.reactant, "product": ends.product, "start": ends.start,
                      "constraints": [list(x) for x in ends.constraints],
                      "pc_constraints": [list(x) for x in ends.pc_constraints]},
        "warnings": warnings,
    }


def _task_counts(session: Session, host_ids: list[int]) -> dict:
    """{host molecule id: {status: n}} of the hosts' tasks."""
    out: dict = {}
    if not host_ids:
        return out
    for molecule_id, status, n in session.exec(
        select(MoleculeState.molecule_id, ComputationTask.status, func.count())
        .select_from(ComputationTask).join(MoleculeState, ComputationTask.state_id == MoleculeState.id)
        .where(col(MoleculeState.molecule_id).in_(host_ids))
        .group_by(col(MoleculeState.molecule_id), col(ComputationTask.status))
    ).all():
        out.setdefault(molecule_id, {})[getattr(status, "value", status)] = n
    return out


def _payload(reaction: TsReaction) -> dict:
    return json.loads(reaction.results_json) if reaction.results_json else {}


def _kcal(barriers: Optional[dict], side: str, key: str) -> Optional[float]:
    return ((barriers or {}).get(side) or {}).get(key)


def _row(reaction: TsReaction, host: Optional[Molecule], counts: dict) -> dict:
    """One reaction as the list shows it; a live reaction whose host is archived reads ``archived`` (T12-9)."""
    payload = _payload(reaction)
    archived = bool(host is not None and host.archived)
    reactant_ids, product_ids = json.loads(reaction.reactant_state_ids), json.loads(reaction.product_state_ids)
    b = payload.get("barriers")
    reported = next((c for c in payload.get("conformers", []) if c.get("reported")), None)
    by_status = counts.get(reaction.host_molecule_id, {})
    return {
        "id": reaction.id, "reaction": host.smiles if host is not None else None,
        "host_molecule_id": reaction.host_molecule_id, "kind": endpoints.kind(len(reactant_ids), len(product_ids)),
        "reactant_state_ids": reactant_ids, "product_state_ids": product_ids,
        "charge": reaction.charge, "multiplicity": reaction.multiplicity, "orca_version": reaction.orca_version,
        "neb_level": reaction.neb_level, "stage": reaction.stage,
        "status": "archived" if archived and reaction.status in _LIVE else reaction.status,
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
        "created_at": reaction.created_at.isoformat() if reaction.created_at else None,
        "updated_at": reaction.updated_at.isoformat() if reaction.updated_at else None,
    }


def _rows(session: Session, reactions: list[TsReaction]) -> list[dict]:
    counts = _task_counts(session, [r.host_molecule_id for r in reactions])
    return [_row(r, session.get(Molecule, r.host_molecule_id), counts) for r in reactions]


@router.post("/api/projects/{name}/ts")
def api_ts_create(name: ProjectName, body: Union[ReactionsBody, ReactionBody]):
    """Create one reaction, or a list (D20) all-or-nothing; no priority field (D19)."""
    specs = [r.model_dump() for r in body.reactions] if isinstance(body, ReactionsBody) else [body.model_dump()]
    with get_session() as session:
        try:
            ids = ts_ops.create_reactions(session, get_active_settings(), name, specs)
        except engine.ReactionRefused as exc:
            return _refused(exc, policy=POLICY)
        reactions = session.exec(select(TsReaction).where(col(TsReaction.id).in_(ids))
                                 .order_by(col(TsReaction.id))).all()
        return {"created": _rows(session, reactions), "policy": POLICY}


@router.get("/api/projects/{name}/ts")
def api_ts_list(name: ProjectName):
    """The project's reactions with stage, status, flag, NEB level and the barrier summary."""
    with get_session() as session:
        reactions = session.exec(select(TsReaction).where(TsReaction.project_name == name)
                                 .order_by(col(TsReaction.id))).all()
        return _rows(session, reactions)


def _reaction(session: Session, name: str, reaction_id: int) -> Optional[TsReaction]:
    reaction = session.get(TsReaction, reaction_id)
    return reaction if reaction is not None and reaction.project_name == name else None


@router.get("/api/projects/{name}/ts/{reaction_id}")
def api_ts_detail(name: ProjectName, reaction_id: int):
    """One reaction: the list row (live stage and status), its spin sets, active bonds and cached results."""
    with get_session() as session:
        reaction = _reaction(session, name, reaction_id)
        if reaction is None:
            return _not_found(reaction_id, name)
        [row] = _rows(session, [reaction])
        bonds = json.loads(reaction.active_bonds_json) if reaction.active_bonds_json else None
        return {
            **row,
            "spin_sets": json.loads(reaction.spin_sets_json) if reaction.spin_sets_json else None,
            "active_bonds": {k: bonds.get(k) for k in ("formed", "broken", "mode")} if bonds else None,
            "mapped_smiles": engine.reaction_options(reaction).get("mapped_smiles"),
            "results": _payload(reaction),
        }


@router.post("/api/projects/{name}/ts/{reaction_id}/retry")
def api_ts_retry(name: ProjectName, reaction_id: int):
    """Restart a failed reaction at the stage it failed (its tasks there and later are rebuilt)."""
    with project_jobs.creation_lock(), get_session() as session:
        reaction = _reaction(session, name, reaction_id)
        if reaction is None:
            return _not_found(reaction_id, name)
        try:
            ts_ops.refuse_write(session, name)
            ts_ops.retry_reaction(session, reaction)
        except engine.ReactionRefused as exc:
            session.rollback()
            return _refused(exc)
        session.commit()
        [row] = _rows(session, [reaction])
        return row


@router.get("/api/projects/{name}/ts/{reaction_id}/delete-preview")
def api_ts_delete_preview(name: ProjectName, reaction_id: int):
    """What deleting the reaction removes (its host molecule's rows and files). Read-only."""
    settings = get_active_settings()
    with get_session() as session:
        reaction = _reaction(session, name, reaction_id)
        if reaction is None:
            return _not_found(reaction_id, name)
        preview = admin_ops.preview_molecule_wipe(session, reaction.host_molecule_id, settings.comp_data_path)
    if preview is None:
        return _not_found(reaction_id, name)
    return {"reaction_id": reaction_id, **preview}


@router.post("/api/projects/{name}/ts/{reaction_id}/delete")
def api_ts_delete(name: ProjectName, reaction_id: int, body: DeleteBody):
    """Delete the reaction with its host molecule; ``confirm`` must equal the reaction SMILES. Irreversible."""
    settings = get_active_settings()
    try:
        with admin_ops.exclusive(f"delete of reaction {reaction_id}"), project_jobs.wiping(name):
            with get_session() as session:
                reaction = _reaction(session, name, reaction_id)
                host = session.get(Molecule, reaction.host_molecule_id) if reaction is not None else None
                if reaction is None or host is None:
                    return _not_found(reaction_id, name)
                if body.confirm != host.smiles:
                    return confirmation_error(host.smiles, body.confirm)
                if project_is_archived(session, name):
                    return JSONResponse(status_code=409, content={"detail": f"project {name} is archived"})
                host_id = host.id
                result = ts_ops.delete_reaction(session, reaction)
                session.commit()
            live = result.pop("live_slurm_ids")
            cancelled, scancel_warning = admin_ops._cancel_scheduled_jobs(
                live, admin_routes._admin_scheduler(settings) if live else None)
            removed, freed = admin_ops._remove_tree(settings.comp_data_path / f"mol_{host_id}")
            admin_ops._reset_disk_usage()
    except engine.ReactionRefused as exc:
        return _refused(exc)
    except (admin_ops.WipeInProgress, project_jobs.JobInProgress, ValueError) as exc:
        return JSONResponse(status_code=409, content={"detail": str(exc)})
    logger.warning("DELETED reaction %d of %r with host molecule %d", reaction_id, name, host_id)
    return {"reaction_id": reaction_id, "deleted": True, "rows": result, "comp_data_removed": removed,
            "jobs_cancelled": cancelled, "scancel_warning": scancel_warning,
            "bytes_freed": freed, "freed_human": admin_ops.human_bytes(freed)}


def _file_task(session: Session, reaction: TsReaction, kind: str, task_id: Optional[int]):
    """The host task whose job folder serves *kind*: *task_id*, else the one the results report."""
    state = engine.host_state(session, reaction)
    tasks = {t.id: (t, i) for t, i in engine.host_tasks(session, state)} if state is not None else {}
    if task_id is not None:
        return tasks.get(task_id, (None,))[0]
    payload = _payload(reaction)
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


@router.get("/api/projects/{name}/ts/{reaction_id}/files/{kind}")
def api_ts_file(name: ProjectName, reaction_id: int, kind: str, task_id: Optional[int] = Query(None)):
    """``xyz`` (the reported TS), ``out``, ``mep``, ``irc`` or ``interp`` of the reaction (``task_id``: that host task's)."""
    if kind != "xyz" and kind not in _FILES:
        return JSONResponse(status_code=400, content={"detail": f"kind must be one of xyz, {', '.join(_FILES)}."})
    if kind == "xyz":
        with get_session() as session:
            reaction = _reaction(session, name, reaction_id)
            if reaction is None:
                return _not_found(reaction_id, name)
            reported = next((c for c in _payload(reaction).get("conformers", []) if c.get("reported")), None)
        if not reported or not reported.get("xyz"):
            return JSONResponse(status_code=404, content={"detail": "The reaction has no reported TS yet."})
        return Response(reported["xyz"], media_type="text/plain", headers={
            "Content-Disposition": f'attachment; filename="ts{reaction_id}_conf{reported["conformer"]}.xyz"'})
    return _while_reading(name, lambda: _job_file(name, reaction_id, kind, task_id))


def _job_file(name: str, reaction_id: int, kind: str, task_id: Optional[int]):
    with get_session() as session:
        reaction = _reaction(session, name, reaction_id)
        if reaction is None:
            return _not_found(reaction_id, name)
        task = _file_task(session, reaction, kind, task_id)
        job = ts_results.export_job(session, task) if task is not None else None
    if task is None:
        return JSONResponse(status_code=404, content={"detail": f"The reaction has no task with a {kind} file."})
    job_dir = Path(job.job_path) if job is not None and job.job_path else None
    path = job_dir / _FILES[kind] if job_dir is not None else None
    if path is None or not path.is_file() or path.resolve().parent != job_dir.resolve():
        return JSONResponse(status_code=404, content={"detail": f"The {kind} file is no longer on disk."})
    return _ReadResponse(path, media_type="text/plain", filename=f"ts{reaction_id}_task{task.id}_{_FILES[kind]}")
