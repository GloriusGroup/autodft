"""Transition-state reactions of a project: species, candidates, preview, create, list, detail, retry, delete, files.

Every route takes ``name: ProjectName``, so only the owner and admin reach it (others get 404, C4).
Writes answer 409 while the project is archived, wiped or has a background job.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Optional, Union

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field
from sqlmodel import Session

from autodft import service
from autodft.analysis import transition_states as ts_results
from autodft.api.identity import Identity
from autodft.api.routes.common import ProjectName, current_identity
from autodft.api.routes.projects import _ReadResponse, _while_reading
from autodft.db import get_session
from autodft.engine import transition_states as engine
from autodft.models import ComputationHeader, TaskStatus, TaskType
from autodft.models.ts_reaction import TsReaction
from autodft.refusals import Refused
from autodft.schemas import ReactionSpec, Submission
from autodft.ts import endpoints, mapping, species

router = APIRouter()

POLICY = "all-or-nothing: the first refused reaction creates none"
WARN_OPEN_SHELL = "open-shell singlet side: barriers from restricted references are unreliable"
WARN_TRUNCATED = "the mapping scored only the first atom matches: equivalent H may be assigned arbitrarily"
WARN_NO_GXTB = "g-xTB lacks an element: the NEB runs at GFN2-xTB"
# kind -> file of the job folder; "xyz" is the reported TS from the cached results.
_FILES = {"out": "output.out", "mep": "input_MEP_trj.xyz", "irc": "input_IRC_Full_trj.xyz",
          "interp": ts_results.NEB_INTERP}


class ReactionsBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reactions: list[ReactionSpec] = Field(min_length=1, max_length=200)


class DeleteBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirm: str


def _not_found(reaction_id: int, name: str) -> Refused:
    return Refused(f"No reaction {reaction_id} in {name}.", 404)


def _hill(formula: Counter) -> str:
    """Hill-order formula text: C, H, then the rest alphabetically."""
    first = ["C", "H"] if formula.get("C") else []
    order = first + sorted(k for k in formula if k not in first)
    return "".join(f"{k}{formula[k] if formula[k] > 1 else ''}" for k in order if formula[k])


def _species(entry: dict) -> dict:
    return {"state_id": entry["state_id"], "molecule_id": entry["molecule_id"], "smiles": entry["smiles"],
            "description": entry["description"], "charge": entry["charge"], "multiplicity": entry["multiplicity"],
            "formula": _hill(entry["formula"])}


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
        raise Refused("reactants must be state ids separated by commas") from None
    if not 1 <= len(ids) <= 2:
        raise Refused("pick one or two reactants")
    with get_session() as session:
        found, skipped = species.species_report(session, name)
    entries = {e["state_id"]: e for e in found}
    for state_id in ids:
        if state_id not in entries:
            reason = skipped.get(state_id, f"not a species of project {name}")
            raise Refused(f"reactant state {state_id}: {reason}")
    picked = [entries[i] for i in ids]
    engine.shared_gates(picked)
    formula = sum((e["formula"] for e in picked), Counter())
    if species.has_metal(formula):
        raise Refused(engine.NO_METALS)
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
            "orca_version": picked[0]["orca_version"], "formula": _hill(formula),
            "charge": sum(e["charge"] for e in picked),
            "spin_set": sorted(int(2 * s) + 1 for s in species.spin_set(react_ms)),
            "singles": singles, "pairs": pairs}


def _bond_labels(symbols: list, bonds) -> list:
    return [{"atoms": [i, j], "label": f"{symbols[i]}{i + 1}-{symbols[j]}{j + 1}"} for i, j in bonds]


@router.post("/api/projects/{name}/ts/preview")
def api_ts_preview(name: ProjectName, body: ReactionSpec):
    """The mapping, active bonds and endpoint geometries before g-xTB; writes nothing."""
    with get_session() as session:
        c = engine.check_reaction(session, name, body.reactants, body.products, body.multiplicity)
    reactants, products = [e["xyz"] for e in c.reactants], [e["xyz"] for e in c.products]
    try:
        found = mapping.map_reaction(reactants, products, body.mapped_smiles)
    except (mapping.MappingError, endpoints.EndpointError) as exc:
        raise Refused(f"no mapping: {exc}") from None
    try:
        ends = endpoints.build(reactants, products, found)
    except endpoints.EndpointError as exc:
        raise Refused(f"no endpoints: {exc}") from None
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
        "kind": ends.kind, "formula": _hill(c.formula), "charge": c.charge, "multiplicity": c.multiplicity,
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


def _payload(reaction: TsReaction) -> dict:
    return json.loads(reaction.results_json) if reaction.results_json else {}


def _rows(identity: Identity, name: str, ids: Optional[list[int]] = None) -> list[dict]:
    """The project's reactions as the list shows them (of *ids* when given)."""
    rows = service.search(identity, "reactions", project=name, limit=None)["items"]
    return [r for r in rows if ids is None or r["id"] in ids]


@router.post("/api/projects/{name}/ts")
def api_ts_create(name: ProjectName, body: Union[ReactionsBody, ReactionSpec],
                  identity: Identity = Depends(current_identity)):
    """Create one reaction, or a list (D20) all-or-nothing; no priority field (D19)."""
    specs = body.reactions if isinstance(body, ReactionsBody) else [body]
    try:
        ids = service.submit(identity, Submission(project=name, reactions=specs))["reactions"]
    except Refused as exc:
        exc.extra["policy"] = POLICY
        raise
    return {"created": _rows(identity, name, ids), "policy": POLICY}


@router.get("/api/projects/{name}/ts")
def api_ts_list(name: ProjectName, identity: Identity = Depends(current_identity)):
    """The project's reactions with stage, status, flag, NEB level and the barrier summary."""
    return _rows(identity, name)


def _reaction(session: Session, name: str, reaction_id: int) -> Optional[TsReaction]:
    reaction = session.get(TsReaction, reaction_id)
    return reaction if reaction is not None and reaction.project_name == name else None


@router.get("/api/projects/{name}/ts/{reaction_id}")
def api_ts_detail(name: ProjectName, reaction_id: int, identity: Identity = Depends(current_identity)):
    """One reaction: the list row (live stage and status), its spin sets, active bonds and cached results."""
    return service.status(identity, project=name, reaction_id=reaction_id)


@router.post("/api/projects/{name}/ts/{reaction_id}/retry")
def api_ts_retry(name: ProjectName, reaction_id: int, identity: Identity = Depends(current_identity)):
    """Restart a failed reaction at the stage it failed (its tasks there and later are rebuilt)."""
    service.rerun(identity, project=name, reaction_id=reaction_id)
    [row] = _rows(identity, name, [reaction_id])
    return row


@router.get("/api/projects/{name}/ts/{reaction_id}/delete-preview")
def api_ts_delete_preview(name: ProjectName, reaction_id: int, identity: Identity = Depends(current_identity)):
    """What deleting the reaction removes (its host molecule's rows and files). Read-only."""
    return service.cancel(identity, project=name, reaction_id=reaction_id)


@router.post("/api/projects/{name}/ts/{reaction_id}/delete")
def api_ts_delete(name: ProjectName, reaction_id: int, body: DeleteBody, identity: Identity = Depends(current_identity)):
    """Delete the reaction with its host molecule; ``confirm`` must equal the reaction SMILES. Irreversible."""
    return service.cancel(identity, project=name, reaction_id=reaction_id, confirm=body.confirm, dry_run=False)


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
        raise Refused(f"kind must be one of xyz, {', '.join(_FILES)}.")
    if kind == "xyz":
        with get_session() as session:
            reaction = _reaction(session, name, reaction_id)
            if reaction is None:
                raise _not_found(reaction_id, name)
            reported = next((c for c in _payload(reaction).get("conformers", []) if c.get("reported")), None)
        if not reported or not reported.get("xyz"):
            raise Refused("The reaction has no reported TS yet.", 404)
        return Response(reported["xyz"], media_type="text/plain", headers={
            "Content-Disposition": f'attachment; filename="ts{reaction_id}_conf{reported["conformer"]}.xyz"'})
    return _while_reading(name, lambda: _job_file(name, reaction_id, kind, task_id))


def _job_file(name: str, reaction_id: int, kind: str, task_id: Optional[int]):
    with get_session() as session:
        reaction = _reaction(session, name, reaction_id)
        if reaction is None:
            raise _not_found(reaction_id, name)
        task = _file_task(session, reaction, kind, task_id)
        job = ts_results.export_job(session, task) if task is not None else None
    if task is None:
        raise Refused(f"The reaction has no task with an {kind} file.", 404)
    job_dir = Path(job.job_path) if job is not None and job.job_path else None
    path = job_dir / _FILES[kind] if job_dir is not None else None
    if path is None or not path.is_file() or path.resolve().parent != job_dir.resolve():
        raise Refused(f"The {kind} file is no longer on disk.", 404)
    return _ReadResponse(path, media_type="text/plain", filename=f"ts{reaction_id}_task{task.id}_{_FILES[kind]}")
