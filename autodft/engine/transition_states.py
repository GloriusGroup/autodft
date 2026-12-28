"""Transition-state reactions: each ts_* task's job input and stored outputs.

A reaction's tasks hang off its host state, whose metadata holds ``ts_reaction_id``.
``TsReaction.active_bonds_json`` is ``{"formed": [[i, j], ...], "broken": [...],
"union": [...], "mode": [i, j] | null}`` (0-based, reactant order). A task's
``inputs_json`` carries its role: ``ts_endpoints`` ``{"role": "rc" | "pc",
"constraints": [["B", i, j, r], ...], "level"?}``, ``ts_neb`` ``{"product_geometry_id",
"level"?}``, ``ts_irc`` ``{"from_task"?}`` (default: the input geometry's task).
Every task the stage machine creates also carries ``stage`` (its reaction stage), ``role`` and,
for TS conformers, ``conformer``.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, NamedTuple, Optional, Sequence

import numpy as np
from sqlalchemy import false, true
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import Session, col, select

from autodft.config import Settings
from autodft.engine.state_machine import paused_project_names
from autodft.extraction import results
from autodft.models import (
    ComputationJob, ComputationTask, Molecule, MoleculeGeometry, MoleculeState, TaskStatus, TaskType,
)
from autodft.models.state import state_metadata
from autodft.models.ts_reaction import STAGES, TsReaction
from autodft.qm.orca import ts_inputs, ts_parser, versions
from autodft.qm.orca.parser import failed_checks
from autodft.ts import endpoints, mapping, species

logger = logging.getLogger(__name__)

# TS-mode floors (cm-1) of ts.json: g-xTB stages, DFT stages (D12).
XTB_FLOOR = -50.0
DFT_FLOOR = -100.0
_XTB_TYPES = (TaskType.ts_endpoints, TaskType.ts_neb, TaskType.ts_confsearch)

# The files a successful job's geometry is read from (by state_machine._judge, before its write).
OUTPUT_FILES: dict[TaskType, str] = {
    TaskType.ts_endpoints: "input.xyz",
    TaskType.ts_neb: ts_parser.NEB_TS_XYZ,
    TaskType.ts_opt: "input.xyz",
}


class TsInputError(ValueError):
    """A ts_* job input that cannot be built from the stored reaction."""


class TsJobInput(NamedTuple):
    header_text: str
    # File name -> text, written next to input.inp.
    extra_files: dict[str, str]
    # File name -> source, copied next to input.inp.
    hessians: dict[str, Path]

    @property
    def staged(self) -> list[str]:
        """The files ORCA reads from scratch (ts.json is read by the parser in the job folder)."""
        return [*self.hessians, *(name for name in self.extra_files if name != ts_parser.TS_JSON)]


def _reaction(session: Session, state: MoleculeState) -> TsReaction:
    reaction_id = state_metadata(state).get("ts_reaction_id")
    reaction = session.get(TsReaction, reaction_id) if reaction_id is not None else None
    if reaction is None:
        raise TsInputError(f"state {state.id} hosts no transition-state reaction")
    return reaction


def _inputs(task: ComputationTask) -> dict:
    inputs = json.loads(task.inputs_json) if task.inputs_json else {}
    if not isinstance(inputs, dict):
        raise TsInputError(f"task {task.id} inputs_json is not an object")
    return inputs


def _bonds(reaction: TsReaction) -> dict:
    if not reaction.active_bonds_json:
        raise TsInputError(f"reaction {reaction.id} has no active bonds yet")
    bonds = json.loads(reaction.active_bonds_json)
    if not isinstance(bonds, dict):
        raise TsInputError(f"reaction {reaction.id} active bonds are not an object")
    return bonds


def _active(bonds: dict) -> list:
    return [*bonds["formed"], *bonds["broken"]]


def _geometry(session: Session, geometry_id: Optional[int], what: str) -> MoleculeGeometry:
    geom = session.get(MoleculeGeometry, geometry_id) if geometry_id is not None else None
    if geom is None:
        raise TsInputError(f"{what} geometry {geometry_id} not found")
    return geom


def _coords(xyz: str) -> np.ndarray:
    lines = xyz.strip().splitlines()
    n = int(lines[0])
    return np.array([[float(v) for v in row.split()[1:4]] for row in lines[2:2 + n]])


def _hessian_source(session: Session, task: ComputationTask) -> Path:
    """The ts_opt Hessian an IRC reads: its ``from_task``'s, else its input geometry's task's."""
    source_id = _inputs(task).get("from_task")
    if source_id is None:
        source_id = _geometry(session, task.input_geometry_id, "IRC input").origin_task_id
    job = results.latest_successful_job(session, source_id) if source_id is not None else None
    path = Path(job.job_path) / "input.hess" if job is not None and job.job_path else None
    if path is None or not path.is_file():
        raise TsInputError(f"the OptTS Hessian of task {source_id} is missing")
    return path


def job_input(session: Session, settings: Settings, task: ComputationTask, state: MoleculeState,
              header_text: str) -> TsJobInput:
    """*task*'s input from the rendered *header_text* of its stage, plus its staged files.

    Raises :class:`TsInputError` (or ``blocks.HeaderConflict``) when it cannot be built.
    """
    reaction = _reaction(session, state)
    bonds = _bonds(reaction)
    inputs = _inputs(task)
    xtb = settings.pipeline.ts_xtb
    extra: dict[str, str] = {}
    hessians: dict[str, Path] = {}
    kind = task.task_type
    if kind == TaskType.ts_endpoints:
        if "constraints" not in inputs:
            raise TsInputError(f"task {task.id} has no endpoint constraints")
        if inputs.get("role") not in ("rc", "pc"):
            raise TsInputError(f"task {task.id} has endpoint role {inputs.get('role')!r}, not rc or pc")
        header_text = ts_inputs.xtb_header(inputs.get("level", reaction.neb_level), inputs["constraints"],
                                           xtb.default_nprocs, xtb.default_mem_per_core)
    elif kind == TaskType.ts_neb:
        header_text = ts_inputs.neb_header(inputs.get("level", reaction.neb_level), ts_inputs.NEB_NIMAGES,
                                           xtb.default_nprocs, xtb.default_mem_per_core)
        extra[ts_inputs.NEB_PRODUCT] = _geometry(session, inputs.get("product_geometry_id"), "product end").xyz_data
    elif kind == TaskType.ts_opt:
        header_text = ts_inputs.ts_opt_header(header_text, (i for bond in _active(bonds) for i in bond))
    elif kind == TaskType.ts_irc:
        header_text = ts_inputs.irc_header(header_text)
        hessians[ts_inputs.IRC_HESSIAN] = _hessian_source(session, task)
    elif kind == TaskType.ts_confsearch:
        # The active bonds held at their lengths in the TS the search starts from.
        coords = _coords(_geometry(session, task.input_geometry_id, "TS").xyz_data)
        header_text = ts_inputs.goat_header(
            header_text, [("B", i, j, float(np.linalg.norm(coords[i] - coords[j]))) for i, j in _active(bonds)])
    floor = XTB_FLOOR if kind in _XTB_TYPES else DFT_FLOOR
    gate = ts_inputs.ts_json(_active(bonds), bonds["union"], bonds.get("mode"), floor,
                             results.imaginary_cutoff(state))
    extra[ts_parser.TS_JSON] = json.dumps(gate) + "\n"
    return TsJobInput(header_text, extra, hessians)


def _store(session: Session, task: ComputationTask, xyz: Optional[str], energy: Optional[float],
           label: str) -> None:
    if not xyz:
        raise TsInputError(f"no {label} geometry in the job's files")
    geom = MoleculeGeometry(state_id=task.state_id, xyz_data=xyz, energy=energy,
                            origin_task_id=task.id, label=label)
    session.add(geom)
    session.flush()
    task.output_geometry_id = geom.id
    session.add(task)


def store_outputs(session: Session, task: ComputationTask, verdict) -> None:
    """Store a successful ts_* job's geometries from its judged *verdict*; raises when one is missing."""
    result, files = verdict.result, verdict.ts_files or {}
    kind = task.task_type
    if kind == TaskType.ts_endpoints:
        role = _inputs(task).get("role")
        if role not in ("rc", "pc"):
            raise TsInputError(f"endpoint role {role!r} is not rc or pc")
        label = "ts_product" if role == "pc" else "ts_reactant"
        _store(session, task, files.get(OUTPUT_FILES[kind]), result.energy, label)
    elif kind == TaskType.ts_neb:
        _store(session, task, files.get(OUTPUT_FILES[kind]), result.energy, "ts_guess")
    elif kind == TaskType.ts_opt:
        _store(session, task, files.get(OUTPUT_FILES[kind]), result.energy, "ts_opt")
    elif kind == TaskType.ts_confsearch and result.conformers:
        from autodft.engine.state_machine import _create_conformer_geometries

        _create_conformer_geometries(session, task, result.conformers, result.conformer_energies,
                                     result.conformer_degeneracies, label_prefix="ts_conf")


# -- creation ------------------------------------------------------------------

MAPPINGS_PER_TICK = 5
N_CONFORMERS = 5  # TS conformers kept, conformer 0 included (D15)
WINDOW = 3.0  # kcal/mol (D15)
SKIP_RMSD = 0.25  # Å: a GOAT row this close to conformer 0 is not re-optimised (P7)
DEDUP_RMSD = 0.1  # Å and
DEDUP_KCAL = 0.1  # kcal/mol: an OptTS result this close to a kept one is a duplicate (design 1.8)
HARTREE_KCAL = 627.509474
NEB_CI_XYZ = "input_NEB-CI_converged.xyz"
_LIVE = ("created", "running")
_SETTLED = (TaskStatus.successful, TaskStatus.failed)
_COPIED_METADATA = ("advanced", "imag_freq_tolerance", "electron_count_tolerance")


class ReactionRefused(ValueError):
    """A reaction that cannot be created or changed, with the reason and its HTTP status."""

    def __init__(self, reason: str, status: int = 400):
        super().__init__(reason)
        self.reason, self.status = reason, status


def _picked(entries: dict, skipped: dict, session: Session, project: str, ids: Sequence[int],
            side: str) -> list:
    out = []
    for state_id in ids:
        if state_id in entries:
            out.append(entries[state_id])
            continue
        state = session.get(MoleculeState, state_id)
        molecule = session.get(Molecule, state.molecule_id) if state is not None else None
        if molecule is None or molecule.project_name != project or molecule.kind is not None:
            raise ReactionRefused(f"{side} state {state_id} is not a species of project {project}")
        raise ReactionRefused(f"{side} state {state_id}: {skipped.get(state_id, 'not pickable')}")
    return out


def create_reaction(session: Session, settings: Settings, project: str, reactant_state_ids: Sequence[int],
                    product_state_ids: Sequence[int], multiplicity: Optional[int] = None,
                    mapped_smiles: Optional[str] = None) -> TsReaction:
    """A new reaction at stage ``mapping`` with its host molecule and state; :class:`ReactionRefused` otherwise."""
    reactant_state_ids, product_state_ids = list(reactant_state_ids), list(product_state_ids)
    try:
        endpoints.kind(len(reactant_state_ids), len(product_state_ids))
    except endpoints.EndpointError as exc:
        raise ReactionRefused(str(exc)) from exc
    if sorted(reactant_state_ids) == sorted(product_state_ids):
        raise ReactionRefused("the products are the reactants")
    found, skipped = species.species_report(session, project)
    entries = {e["state_id"]: e for e in found}
    reactants = _picked(entries, skipped, session, project, reactant_state_ids, "reactant")
    products = _picked(entries, skipped, session, project, product_state_ids, "product")
    picked = reactants + products
    molecules = [session.get(Molecule, e["molecule_id"]) for e in picked]
    if any(m.archived for m in molecules):
        raise ReactionRefused(f"project {project} is archived", 409)
    used = sorted({e["orca_version"] for e in picked})
    if len(used) > 1:
        raise ReactionRefused(f"the species run on different ORCA versions ({' and '.join(used)}); "
                              "a reaction runs on one")
    if len({e["family_key"] for e in picked}) > 1:
        raise ReactionRefused("the species do not share one method family (headers and Advanced settings)")
    formula = sum((e["formula"] for e in reactants), Counter())
    if formula != sum((e["formula"] for e in products), Counter()):
        raise ReactionRefused("reactants and products do not contain the same atoms")
    charge = sum(e["charge"] for e in reactants)
    if charge != sum(e["charge"] for e in products):
        raise ReactionRefused("reactants and products do not have the same total charge")
    if species.has_metal(formula):
        raise ReactionRefused("reactions with a metal are not supported: bonds to metals are not perceived")
    react_ms, prod_ms = [e["multiplicity"] for e in reactants], [e["multiplicity"] for e in products]
    allowed = species.allowed_multiplicities(react_ms, prod_ms)
    if not allowed:
        raise ReactionRefused("spin-forbidden: the reactant and product spins do not couple to a common total")
    if multiplicity is None:
        multiplicity = allowed[0]
    elif multiplicity not in allowed:
        raise ReactionRefused(f"multiplicity {multiplicity} is not one of the allowed {allowed}")

    first = session.get(MoleculeState, reactants[0]["state_id"])
    host = Molecule(smiles=">>".join(".".join(e["smiles"] for e in side) for side in (reactants, products)),
                    project_name=project, priority=max(m.priority for m in molecules), kind="ts")
    session.add(host)
    session.flush()
    # P4: GFN2-xTB from the start when g-xTB lacks an element.
    neb_level = "gxtb" if species.gxtb_covers(formula) else "gfn2"
    options = {"species_geometry_ids": {"reactants": [e["geometry_id"] for e in reactants],
                                        "products": [e["geometry_id"] for e in products]},
               "neb_level": neb_level}
    if mapped_smiles:
        options["mapped_smiles"] = mapped_smiles
    reaction = TsReaction(
        project_name=project, host_molecule_id=host.id, reactant_state_ids=json.dumps(reactant_state_ids),
        product_state_ids=json.dumps(product_state_ids), charge=charge, multiplicity=multiplicity,
        spin_sets_json=json.dumps({"reactants": _ms(react_ms), "products": _ms(prod_ms), "allowed": allowed}),
        orca_version=used[0], neb_level=neb_level,
        options_json=json.dumps(options),
    )
    session.add(reaction)
    session.flush()
    source = state_metadata(first)
    metadata = {key: source[key] for key in _COPIED_METADATA if key in source}
    metadata.update(orca_version=used[0], ts_reaction_id=reaction.id)
    session.add(MoleculeState(
        molecule_id=host.id, description="TS", multiplicity=multiplicity, charge=charge,
        metadata_json=json.dumps(metadata), confsearch_header_id=first.confsearch_header_id,
        optimization_header_id=first.optimization_header_id, singlepoint_header_id=first.singlepoint_header_id,
    ))
    session.flush()
    logger.info("Reaction %d created in %s: %s (M=%d)", reaction.id, project, host.smiles, multiplicity)
    return reaction


def _ms(multiplicities: list) -> list:
    return sorted(int(2 * s) + 1 for s in species.spin_set(multiplicities))


# -- the stage machine ---------------------------------------------------------

def advance_transition_states(session: Session, settings: Settings) -> None:
    """Move every live reaction on as far as its finished tasks allow."""
    live = session.exec(select(TsReaction).where(col(TsReaction.status).in_(_LIVE))
                        .order_by(col(TsReaction.id))).all()
    if not live:
        return
    paused = paused_project_names(session)
    mapped = 0
    for reaction in live:
        host = session.get(Molecule, reaction.host_molecule_id)
        if host is None or host.archived or host.project_name in paused:
            continue
        if reaction.stage == "mapping":
            if mapped >= MAPPINGS_PER_TICK:
                continue
            mapped += 1
        try:
            _advance(session, reaction, host)
        except SQLAlchemyError:
            raise  # the session is unusable; the step rolls back
        except Exception:  # noqa: BLE001 - one reaction must not stop the rest
            logger.exception("TS step failed for reaction %d", reaction.id)
    session.flush()


class _Ctx(NamedTuple):
    session: Session
    reaction: TsReaction
    state: MoleculeState
    tasks: list  # (task, inputs) of the host state, by id


def _advance(session: Session, reaction: TsReaction, host: Molecule) -> None:
    state = session.exec(select(MoleculeState).where(MoleculeState.molecule_id == host.id)).first()
    if state is None:
        _fail(reaction, "the host state is missing")
        return
    while reaction.status in _LIVE:
        stage = reaction.stage
        _STAGE_FNS[stage](_Ctx(session, reaction, state, _host_tasks(session, state)))
        if reaction.stage == stage:
            break
    session.add(reaction)


def _host_tasks(session: Session, state: MoleculeState) -> list:
    tasks = session.exec(select(ComputationTask).where(ComputationTask.state_id == state.id)
                         .order_by(col(ComputationTask.id))).all()
    return [(t, _inputs(t)) for t in tasks]


def _of(ctx: _Ctx, stage: str, **match) -> list:
    """The host's tasks created at *stage* whose inputs hold *match*, oldest first."""
    return [t for t, i in ctx.tasks if i.get("stage") == stage and all(i.get(k) == v for k, v in match.items())]


def _touch(reaction: TsReaction) -> None:
    reaction.updated_at = datetime.now(timezone.utc)


def _to(reaction: TsReaction, stage: str) -> None:
    logger.info("Reaction %d: %s -> %s", reaction.id, reaction.stage, stage)
    reaction.stage, reaction.status = stage, "running"
    _touch(reaction)


def _fail(reaction: TsReaction, error: str) -> None:
    logger.warning("Reaction %d failed at %s: %s", reaction.id, reaction.stage, error)
    reaction.status, reaction.error = "failed", error[:500]
    _touch(reaction)


def _new_task(ctx: _Ctx, task_type: TaskType, stage: str, header_id: Optional[int], geometry_id: Optional[int],
              depends_on: Optional[int] = None, **inputs) -> ComputationTask:
    task = ComputationTask(task_type=task_type, state_id=ctx.state.id, header_id=header_id,
                           input_geometry_id=geometry_id, depends_on_task_id=depends_on, has_followups=False,
                           status=TaskStatus.created, inputs_json=json.dumps({"stage": stage, **inputs}))
    ctx.session.add(task)
    ctx.session.flush()
    ctx.tasks.append((task, _inputs(task)))
    return task


def _new_geometry(ctx: _Ctx, xyz: str, label: str) -> MoleculeGeometry:
    geom = MoleculeGeometry(state_id=ctx.state.id, xyz_data=xyz, label=label)
    ctx.session.add(geom)
    ctx.session.flush()
    return geom


def _open(task: ComputationTask) -> bool:
    return task.status not in _SETTLED


def _reason(session: Session, task: ComputationTask) -> str:
    """The fail_reason of *task*'s latest failed job."""
    job = session.exec(select(ComputationJob).where(
        ComputationJob.task_id == task.id, col(ComputationJob.success).is_(False),
    ).order_by(col(ComputationJob.attempt).desc(), col(ComputationJob.id).desc())).first()
    return (job.fail_reason or "") if job is not None else ""


def _failure(session: Session, task: ComputationTask) -> str:
    return f"task {task.id}: {_reason(session, task) or 'failed'}"


def _options(reaction: TsReaction) -> dict:
    return json.loads(reaction.options_json) if reaction.options_json else {}


def _species_xyz(session: Session, reaction: TsReaction) -> tuple[list, list]:
    ids = _options(reaction).get("species_geometry_ids")
    if not ids:
        raise endpoints.EndpointError("the reaction names no species geometries")
    out = []
    for side in ("reactants", "products"):
        geoms = [session.get(MoleculeGeometry, i) for i in ids[side]]
        if any(g is None for g in geoms):
            raise endpoints.EndpointError(f"a {side[:-1]} geometry is gone")
        out.append([g.xyz_data for g in geoms])
    return out[0], out[1]


def _mapping(reaction: TsReaction) -> dict:
    return json.loads(reaction.mapping_json)


def _build(session: Session, reaction: TsReaction, stretch: Optional[float] = None) -> endpoints.Endpoints:
    """The reaction's Endpoints under its stored mapping (never used for the 1->1 product end after storing it)."""
    m = _mapping(reaction)
    reactants, products = _species_xyz(session, reaction)
    found = mapping.MappingResult(m["mapping"], [tuple(e) for e in m["formed"]], [tuple(e) for e in m["broken"]],
                                  m["n_matches"], m["n_rearrangements"], m["truncated"])
    return endpoints.build(reactants, products, found, stretch)


def _stage_mapping(ctx: _Ctx) -> None:
    reaction = ctx.reaction
    try:
        reactants, products = _species_xyz(ctx.session, reaction)
        found = mapping.map_reaction(reactants, products, _options(reaction).get("mapped_smiles"))
    except (mapping.MappingError, endpoints.EndpointError) as exc:
        _fail(reaction, f"no mapping: {exc}")
        return
    try:
        ends = endpoints.build(reactants, products, found)
    except endpoints.EndpointError as exc:
        _fail(reaction, f"no endpoints: {exc}")
        return
    pairs = lambda bonds: sorted([int(i), int(j)] for i, j in bonds)  # noqa: E731
    reaction.mapping_json = json.dumps({
        "kind": ends.kind, "mapping": [int(p) for p in found.mapping], "formed": pairs(found.formed),
        "broken": pairs(found.broken), "n_matches": found.n_matches, "n_rearrangements": found.n_rearrangements,
        "truncated": found.truncated, "reactant_bonds": pairs(ends.reactant_bonds),
        "product_bonds": pairs(ends.product_bonds), "reactant_fragments": ends.reactant_fragments,
        "product_fragments": ends.product_fragments,
    })
    reaction.active_bonds_json = json.dumps({
        "formed": pairs(found.formed), "broken": pairs(found.broken),
        "union": pairs(ends.reactant_bonds | ends.product_bonds), "mode": None,
    })
    _to(reaction, "endpoints")


# -- endpoints -----------------------------------------------------------------

_LABELS = {"rc": "ts_reactant", "pc": "ts_product"}


def _endpoint_task(ctx: _Ctx, role: str, start_id: int, stretch: Optional[float]) -> None:
    ends = _build(ctx.session, ctx.reaction, stretch)
    constraints = ends.pc_constraints if ends.kind == "2to2" and role == "pc" else ends.constraints
    inputs = {"role": role, "constraints": [list(c) for c in constraints]}
    if stretch is not None:
        inputs["stretch"] = stretch
    # xTB stages ignore the header text (job_input); the optimisation header is a placeholder.
    _new_task(ctx, TaskType.ts_endpoints, "endpoints", ctx.state.optimization_header_id, start_id, **inputs)


def _start(ctx: _Ctx, role: str, stretch: Optional[float], rc: Optional[ComputationTask]) -> int:
    """Input geometry of an endpoint optimisation: the rc's output for a 2->2 pc, else the built start."""
    if rc is not None:
        return rc.output_geometry_id
    return _new_geometry(ctx, _build(ctx.session, ctx.reaction, stretch).start, "ts_start").id


def _endpoint_gate(session: Session, task: ComputationTask, m: dict) -> Optional[str]:
    """Why a finished endpoint optimisation does not give its complex; None when it does."""
    if task.status == TaskStatus.failed:
        return _failure(session, task)
    geom = session.get(MoleculeGeometry, task.output_geometry_id) if task.output_geometry_id else None
    if geom is None:
        return f"task {task.id} stored no geometry"
    side = "reactant" if _inputs(task)["role"] == "rc" else "product"
    try:
        same = endpoints.graph_ok(geom.xyz_data, [tuple(b) for b in m[f"{side}_bonds"]])
        contact = endpoints.min_contact(geom.xyz_data, m[f"{side}_fragments"])
    except (mapping.MappingError, ValueError, IndexError) as exc:
        return f"the {side} complex of task {task.id} is unreadable: {exc}"
    if not same:
        return f"the {side} complex of task {task.id} lost or gained bonds"
    if contact < endpoints.MIN_CONTACT:
        return (f"the {side} complex of task {task.id} has a contact of {contact:.2f} Å "
                f"(below {endpoints.MIN_CONTACT} Å)")
    return None


def _endpoint_step(ctx: _Ctx, role: str, m: dict, rc: Optional[ComputationTask] = None) -> Optional[ComputationTask]:
    """Run *role*'s optimisation (one retry at 3.5 Å); its passing task, or None while open or failed."""
    tasks = _of(ctx, "endpoints", role=role)
    if not tasks:
        stretch = _inputs(rc).get("stretch") if rc is not None else None
        _endpoint_task(ctx, role, _start(ctx, role, stretch, rc), stretch)
        return None
    last = tasks[-1]
    if _open(last):
        return None
    why = _endpoint_gate(ctx.session, last, m)
    if why is None:
        return last
    if len(tasks) == 1:
        stretch = endpoints.RETRY_STRETCH
        _endpoint_task(ctx, role, _start(ctx, role, stretch, rc), stretch)
        return None
    _fail(ctx.reaction, f"endpoints failed: {why}")
    return None


def _stage_endpoints(ctx: _Ctx) -> None:
    m = _mapping(ctx.reaction)
    kind = m["kind"]
    if kind == "1to1":
        # Stored once; the aligned product end is never rebuilt from the mapping (E4).
        ends = _build(ctx.session, ctx.reaction)
        _new_geometry(ctx, ends.reactant, "ts_reactant")
        _new_geometry(ctx, ends.product, "ts_product")
        _to(ctx.reaction, "neb")
        return
    if kind in ("2to1", "1to2"):
        role = "rc" if kind == "2to1" else "pc"
        if not _of(ctx, "endpoints"):
            # The side as is: the product of 2->1 in reactant order, the reactant of 1->2.
            ends = _build(ctx.session, ctx.reaction)
            fixed = "pc" if role == "rc" else "rc"
            _new_geometry(ctx, ends.product if fixed == "pc" else ends.reactant, _LABELS[fixed])
        if _endpoint_step(ctx, role, m) is not None:
            _to(ctx.reaction, "neb")
        return
    rc = _endpoint_step(ctx, "rc", m)
    if rc is not None and _endpoint_step(ctx, "pc", m, rc) is not None:
        _to(ctx.reaction, "neb")


def _endpoint_pair(ctx: _Ctx) -> tuple[int, int]:
    """Geometry ids of the reactant and product ends the NEB runs between."""
    found = {}
    for role, label in _LABELS.items():
        built = [t for t in _of(ctx, "endpoints", role=role) if t.status == TaskStatus.successful]
        if built:
            found[role] = built[-1].output_geometry_id
        else:
            found[role] = ctx.session.exec(select(MoleculeGeometry.id).where(
                MoleculeGeometry.state_id == ctx.state.id, MoleculeGeometry.label == label,
                col(MoleculeGeometry.origin_task_id).is_(None),
            ).order_by(col(MoleculeGeometry.id).desc())).first()
    return found["rc"], found["pc"]


# -- NEB, OptTS, IRC -----------------------------------------------------------

def _mode_bond(reactant: str, product: str, bonds: dict) -> Optional[list]:
    """The active bond whose length changes most between the two ends (the TS_Mode rung)."""
    r, p = _coords(reactant), _coords(product)
    best = None
    for i, j in _active(bonds):
        change = abs(float(np.linalg.norm(p[i] - p[j]) - np.linalg.norm(r[i] - r[j])))
        if best is None or change > best[0] + 1e-9:
            best = (change, [i, j])
    return best[1] if best is not None else None


def _stage_neb(ctx: _Ctx) -> None:
    reaction = ctx.reaction
    tasks = _of(ctx, "neb")
    if not tasks:
        rc, pc = _endpoint_pair(ctx)
        if rc is None or pc is None:
            _fail(reaction, "the NEB ends are missing")
            return
        bonds = _bonds(reaction)
        bonds["mode"] = _mode_bond(ctx.session.get(MoleculeGeometry, rc).xyz_data,
                                   ctx.session.get(MoleculeGeometry, pc).xyz_data, bonds)
        reaction.active_bonds_json = json.dumps(bonds)
        _new_task(ctx, TaskType.ts_neb, "neb", ctx.state.optimization_header_id, rc, role="neb",
                  product_geometry_id=pc, level=reaction.neb_level)
        return
    last = tasks[-1]
    if _open(last):
        return
    if last.status == TaskStatus.successful:
        _to(reaction, "ts_opt")
        return
    reason = _reason(ctx.session, last)
    if ts_parser.NEB_INTERMEDIATE in failed_checks(reason):
        _fail(reaction, "NEB found an intermediate: the step is not elementary")
        return
    if _inputs(last).get("level") == "gfn2":
        _fail(reaction, f"NEB-TS failed: {_failure(ctx.session, last)}")
        return
    # P5: once at GFN2-xTB between the same ends.
    reaction.neb_level = "gfn2"
    _new_task(ctx, TaskType.ts_neb, "neb", last.header_id, last.input_geometry_id, role="neb",
              product_geometry_id=_inputs(last)["product_geometry_id"], level="gfn2")


def _neb(ctx: _Ctx) -> ComputationTask:
    return [t for t in _of(ctx, "neb") if t.status == TaskStatus.successful][-1]


def _ci_geometry(ctx: _Ctx, neb: ComputationTask) -> Optional[int]:
    job = results.latest_successful_job(ctx.session, neb.id)
    try:
        text = (Path(job.job_path) / NEB_CI_XYZ).read_text(encoding="utf-8") if job and job.job_path else ""
    except OSError:
        text = ""
    return _new_geometry(ctx, text, "ts_ci").id if text.strip() else None


def _stage_ts_opt(ctx: _Ctx) -> None:
    tasks = _of(ctx, "ts_opt")
    neb = _neb(ctx)
    if not tasks:
        _new_task(ctx, TaskType.ts_opt, "ts_opt", ctx.state.optimization_header_id, neb.output_geometry_id,
                  role="ts", conformer=0, from_task=neb.id)
        return
    last = tasks[-1]
    if _open(last):
        return
    if last.status == TaskStatus.successful:
        _to(ctx.reaction, "irc")
        return
    if len(tasks) > 1:
        _fail(ctx.reaction, f"OptTS failed from the NEB saddle and its climbing image: {_failure(ctx.session, last)}")
        return
    # P6: once more from the NEB's climbing image.
    ci = _ci_geometry(ctx, neb)
    if ci is None:
        _fail(ctx.reaction, f"OptTS failed and the NEB kept no climbing image: {_failure(ctx.session, last)}")
        return
    _new_task(ctx, TaskType.ts_opt, "ts_opt", ctx.state.optimization_header_id, ci, role="ts", conformer=0,
              from_task=neb.id, geometry="ci")


def _ts0(ctx: _Ctx) -> ComputationTask:
    """The stage-4 OptTS: conformer 0."""
    return [t for t in _of(ctx, "ts_opt") if t.status == TaskStatus.successful][-1]


def irc_verdict(session: Session, task: ComputationTask, m: dict) -> Optional[str]:
    """None when the IRC's two ends are the reactant and product (complex) graphs, else the flag."""
    if task.status != TaskStatus.successful:
        return "IRC failed"
    record = results.for_task(session, task) or {}
    ends = record.get("irc_end_xyz") or [None, None]
    if any(not e for e in ends):
        return "IRC failed"
    try:
        got = {frozenset(endpoints.bonds([e])) for e in ends}
    except mapping.MappingError:
        return "IRC failed"
    want = {frozenset(tuple(b) for b in m[f"{side}_bonds"]) for side in ("reactant", "product")}
    return None if got == want else "connects other species"


def _irc_step(ctx: _Ctx, stage: str, opt: ComputationTask, conformer: int) -> bool:
    """Run the IRC of *opt*; True once it is judged (the flag set)."""
    tasks = _of(ctx, stage)
    if not tasks:
        _new_task(ctx, TaskType.ts_irc, stage, ctx.state.optimization_header_id, opt.output_geometry_id,
                  role="irc", conformer=conformer, from_task=opt.id)
        return False
    if _open(tasks[-1]):
        return False
    ctx.reaction.flag = irc_verdict(ctx.session, tasks[-1], _mapping(ctx.reaction))
    return True


def _stage_irc(ctx: _Ctx) -> None:
    if _irc_step(ctx, "irc", _ts0(ctx), 0):
        _to(ctx.reaction, "confsearch")


# -- TS conformers -------------------------------------------------------------

def _goat_header_id(session: Session, state: MoleculeState) -> int:
    """The species' confsearch header, else the seeded g-xTB GOAT one (P8)."""
    if state.confsearch_header_id is not None:
        return state.confsearch_header_id
    from autodft.engine.entrypoint_processor import _get_or_create_header
    from autodft.qm.orca.defaults import DEFAULT_HEADER_CONFSEARCH

    return _get_or_create_header(session, DEFAULT_HEADER_CONFSEARCH, live_first=True).id


def _stage_confsearch(ctx: _Ctx) -> None:
    tasks = _of(ctx, "confsearch")
    if not tasks:
        _new_task(ctx, TaskType.ts_confsearch, "confsearch", _goat_header_id(ctx.session, ctx.state),
                  _ts0(ctx).output_geometry_id, role="confsearch")
        return
    if not _open(tasks[-1]):
        # A failed GOAT leaves conformer 0 alone.
        _to(ctx.reaction, "conf_opt")


def _rmsd(a: str, b: str) -> float:
    return mapping.rmsd_aligned(_coords(a), _coords(b))


def pick_conformers(ts0: str, rows: list, n: int = N_CONFORMERS - 1, window: float = WINDOW) -> list:
    """GOAT geometries to re-optimise: within *window*, not within SKIP_RMSD of *ts0*, at most *n* (P7)."""
    out = []
    for geom in sorted(rows, key=lambda g: (g.relative_energy or 0.0, g.id)):
        if len(out) >= n:
            break
        if (geom.relative_energy or 0.0) <= window and _rmsd(geom.xyz_data, ts0) >= SKIP_RMSD:
            out.append(geom)
    return out


def _stage_conf_opt(ctx: _Ctx) -> None:
    tasks = _of(ctx, "conf_opt")
    if not tasks:
        goat = _of(ctx, "confsearch")[-1]
        rows = ctx.session.exec(select(MoleculeGeometry).where(MoleculeGeometry.origin_task_id == goat.id)).all() \
            if goat.status == TaskStatus.successful else []
        ts0 = _ts0(ctx)
        options = _options(ctx.reaction)
        picked = pick_conformers(ctx.session.get(MoleculeGeometry, ts0.output_geometry_id).xyz_data, rows,
                                 options.get("n_conformers", N_CONFORMERS) - 1, options.get("window", WINDOW))
        for n, geom in enumerate(picked, 1):
            _new_task(ctx, TaskType.ts_opt, "conf_opt", ctx.state.optimization_header_id, geom.id,
                      role="ts", conformer=n)
        if picked:
            return
    if not any(_open(t) for t in tasks):
        _to(ctx.reaction, "singlepoint")


def _conformer_opts(ctx: _Ctx) -> list:
    """(conformer, successful OptTS) of conformer 0 and every re-optimised GOAT conformer."""
    out = [(0, _ts0(ctx))]
    for task in _of(ctx, "conf_opt"):
        if task.status == TaskStatus.successful and task.output_geometry_id is not None:
            out.append((_inputs(task)["conformer"], task))
    return out


def dedup(entries: list) -> list:
    """*entries* ``(key, xyz, energy Eh)`` without those within DEDUP_RMSD and DEDUP_KCAL of an earlier kept one."""
    kept = []
    for key, xyz, energy in entries:
        if not any(energy is not None and e is not None and abs(energy - e) * HARTREE_KCAL < DEDUP_KCAL
                   and _rmsd(xyz, x) < DEDUP_RMSD for _, x, e in kept):
            kept.append((key, xyz, energy))
    return [key for key, _, _ in kept]


def _stage_singlepoint(ctx: _Ctx) -> None:
    tasks = _of(ctx, "singlepoint")
    if not tasks:
        opts = dict(_conformer_opts(ctx))
        geoms = {n: ctx.session.get(MoleculeGeometry, t.output_geometry_id) for n, t in opts.items()}
        for n in dedup([(n, geoms[n].xyz_data, geoms[n].energy) for n in sorted(opts)]):
            _new_task(ctx, TaskType.ts_singlepoint, "singlepoint", ctx.state.singlepoint_header_id,
                      opts[n].output_geometry_id, depends_on=opts[n].id, role="sp", conformer=n,
                      from_task=opts[n].id)
        return
    if any(_open(t) for t in tasks):
        return
    if not any(t.status == TaskStatus.successful for t in tasks):
        _fail(ctx.reaction, "no TS conformer finished its singlepoint")
        return
    _to(ctx.reaction, "irc_lowest")


def _free_energy(session: Session, sp: ComputationTask) -> Optional[float]:
    """E(sp) + (G - E(el)) of the conformer's OptTS; None without either."""
    opt = session.get(ComputationTask, sp.depends_on_task_id) if sp.depends_on_task_id else None
    sp_record = results.for_task(session, sp) or {}
    opt_record = results.for_task(session, opt) if opt is not None else None
    energy, correction = sp_record.get("energy"), (opt_record or {}).get("free_energy_correction")
    return energy + correction if energy is not None and correction is not None else None


def lowest_conformer(ctx: _Ctx) -> Optional[tuple]:
    """(conformer, OptTS) of the lowest-G TS conformer with a singlepoint; None without G."""
    best = None
    for sp in _of(ctx, "singlepoint"):
        if sp.status != TaskStatus.successful:
            continue
        g = _free_energy(ctx.session, sp)
        if g is not None and (best is None or g < best[0]):
            best = (g, _inputs(sp)["conformer"], ctx.session.get(ComputationTask, sp.depends_on_task_id))
    return best[1:] if best is not None else None


def _stage_irc_lowest(ctx: _Ctx) -> None:
    lowest = lowest_conformer(ctx)
    # D13: a second IRC only when a conformer beats the stage-4 TS; its verdict is the one on record.
    if lowest is None or lowest[0] == 0 or _irc_step(ctx, "irc_lowest", lowest[1], lowest[0]):
        _to(ctx.reaction, "done")


def reaction_results(session: Session, reaction: TsReaction) -> dict:
    """The reaction's cached results (Task 12 fills this in)."""
    return {}


def _stage_done(ctx: _Ctx) -> None:
    ctx.reaction.results_json = json.dumps(reaction_results(ctx.session, ctx.reaction))
    ctx.reaction.status = "successful"
    _touch(ctx.reaction)
    logger.info("Reaction %d done", ctx.reaction.id)


_STAGE_FNS: dict[str, Callable[[_Ctx], None]] = {
    "mapping": _stage_mapping, "endpoints": _stage_endpoints, "neb": _stage_neb, "ts_opt": _stage_ts_opt,
    "irc": _stage_irc, "confsearch": _stage_confsearch, "conf_opt": _stage_conf_opt,
    "singlepoint": _stage_singlepoint, "irc_lowest": _stage_irc_lowest, "done": _stage_done,
}


# -- retry and delete ----------------------------------------------------------

def _settled_or_refuse(session: Session, task_ids: list) -> None:
    from autodft.api.admin_ops import in_flight_jobs

    if in_flight_jobs(session, task_ids):
        raise ReactionRefused("the reaction still has jobs queued or running; cancel them first", 409)


def retry_reaction(session: Session, reaction: TsReaction) -> TsReaction:
    """Restart a failed reaction at the stage it failed: that stage's and later tasks and geometries go."""
    from autodft.api.admin_ops import _delete_task_rows

    if reaction.status != "failed":
        raise ReactionRefused(f"reaction {reaction.id} has not failed", 409)
    state = session.exec(select(MoleculeState).where(MoleculeState.molecule_id == reaction.host_molecule_id)).first()
    stage = reaction.stage
    tasks = _host_tasks(session, state) if state is not None else []
    later = set(STAGES[STAGES.index(stage):])
    gone = [t for t, i in tasks if i.get("stage") in later]
    task_ids = [t.id for t in gone]
    _settled_or_refuse(session, task_ids)
    # Up to the endpoints every geometry goes; later only the dropped tasks' and the CI restart's.
    early = STAGES.index(stage) <= STAGES.index("endpoints")
    ci = STAGES.index(stage) <= STAGES.index("ts_opt")
    geometry_ids = list(session.exec(select(MoleculeGeometry.id).where(
        MoleculeGeometry.state_id == state.id,
        true() if early else (col(MoleculeGeometry.origin_task_id).in_(task_ids)
                              | ((MoleculeGeometry.label == "ts_ci") if ci else false())),
    )).all()) if state is not None else []
    job_ids = list(session.exec(select(ComputationJob.id).where(col(ComputationJob.task_id).in_(task_ids))).all()) \
        if task_ids else []
    _delete_task_rows(session, task_ids, geometry_ids, job_ids)
    if stage == "mapping":
        reaction.mapping_json = reaction.active_bonds_json = None
    if STAGES.index(stage) <= STAGES.index("neb"):
        reaction.neb_level = _options(reaction).get("neb_level", "gxtb")
    if STAGES.index(stage) <= STAGES.index("irc"):
        reaction.flag = None
    reaction.status = "created" if stage == "mapping" else "running"
    reaction.error = None
    _touch(reaction)
    session.add(reaction)
    session.flush()
    logger.info("Reaction %d restarted at %s", reaction.id, stage)
    return reaction


def delete_reaction(session: Session, reaction: TsReaction) -> dict:
    """Delete *reaction* with its host molecule, tasks, jobs and geometries; row counts by table."""
    from autodft.api.admin_ops import _delete_molecule_rows, _descendants

    _, task_ids, _, _ = _descendants(session, [reaction.host_molecule_id])
    _settled_or_refuse(session, task_ids)
    host_id = reaction.host_molecule_id
    session.delete(reaction)
    session.flush()
    counts = _delete_molecule_rows(session, [host_id])
    logger.info("Reaction %d deleted with host molecule %d", reaction.id, host_id)
    return {"ts_reactions": 1, **counts}
