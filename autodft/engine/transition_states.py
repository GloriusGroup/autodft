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
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Collection, NamedTuple, Optional, Sequence

import numpy as np
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import Session, col, select

from autodft.analysis.units import HARTREE_TO_KCAL
from autodft.config import Settings
from autodft.engine import conformer_selection
from autodft.engine.state_machine import paused_project_names
from autodft.extraction import results
from autodft.models import (
    ComputationJob, ComputationTask, Molecule, MoleculeGeometry, MoleculeState, TaskStatus, TaskType,
)
from autodft.models.state import state_metadata
from autodft.models.ts_reaction import LIVE, TsReaction
from autodft.qm.orca import ts_inputs, ts_parser, versions
from autodft.qm.orca.parser import failed_checks
from autodft.refusals import Refused, see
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
MAPPING_BUDGET_S = 10.0  # mapping time per tick; later mappings wait for the next tick
N_CONFORMERS = 5  # TS conformers kept, conformer 0 included (D15)
WINDOW = 3.0  # kcal/mol (D15)
SKIP_RMSD = 0.25  # Å: a GOAT row this close to conformer 0 is not re-optimised (P7)
DEDUP_RMSD = conformer_selection.DUPLICATE_RMSD  # Å and
DEDUP_KCAL = 0.1  # kcal/mol: an OptTS result this close to a kept one is a duplicate (design 1.8)
NEB_CI_XYZ = "input_NEB-CI_converged.xyz"
_SETTLED = (TaskStatus.successful, TaskStatus.failed)
_COPIED_METADATA = ("advanced", "imag_freq_tolerance", "electron_count_tolerance")


_SPECIES_DOCS = "guide/transition-states.md#species-and-what-may-be-combined"


class ReactionRefused(Refused, ValueError):
    """A reaction that cannot be created or changed."""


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
            raise ReactionRefused(f"{side} state {state_id} is not a species of project {project}: submit its "
                                  f"molecule to the project first; a molecule's status lists its state ids. "
                                  f"{see(_SPECIES_DOCS)}")
        reason = skipped.get(state_id, "not pickable")
        wait = " Wait until its molecule's status shows it finished, then retry." \
            if reason == species.UNFINISHED else ""
        raise ReactionRefused(f"{side} state {state_id}: {reason}{wait} {see(_SPECIES_DOCS)}")
    return out


class Checked(NamedTuple):
    """A reaction that passed :func:`check_reaction`: species entries, version, atoms, charge, spins."""

    reactants: list
    products: list
    orca_version: str
    formula: Counter
    charge: int
    react_ms: list
    prod_ms: list
    allowed: list
    multiplicity: int


NO_METALS = "reactions with a metal are not supported: bonds to metals are not perceived"
ONE_FAMILY = "the species do not share one method family (headers and Advanced settings)"


def shared_gates(picked: list) -> None:
    """The ORCA-version and method-family gates, shared by create and the product picker."""
    used = sorted({e["orca_version"] for e in picked})
    if len(used) > 1:
        raise ReactionRefused(f"the species run on different ORCA versions ({' and '.join(used)}); "
                              "a reaction runs on one")
    if len({e["family_key"] for e in picked}) > 1:
        raise ReactionRefused(ONE_FAMILY)


def check_reaction(session: Session, project: str, reactant_state_ids: Sequence[int],
                   product_state_ids: Sequence[int], multiplicity: Optional[int] = None,
                   report: Optional[tuple] = None) -> Checked:
    """The creation gates (reads only); :class:`ReactionRefused` on the first that fails.

    *report* is ``species.species_report(session, project)`` when the caller already has it.
    """
    reactant_state_ids, product_state_ids = list(reactant_state_ids), list(product_state_ids)
    try:
        endpoints.kind(len(reactant_state_ids), len(product_state_ids))
    except endpoints.EndpointError as exc:
        raise ReactionRefused(str(exc)) from exc
    if sorted(reactant_state_ids) == sorted(product_state_ids):
        raise ReactionRefused("the products are the reactants")
    found, skipped = report if report is not None else species.species_report(session, project)
    entries = {e["state_id"]: e for e in found}
    reactants = _picked(entries, skipped, session, project, reactant_state_ids, "reactant")
    products = _picked(entries, skipped, session, project, product_state_ids, "product")
    picked = reactants + products
    molecules = [session.get(Molecule, e["molecule_id"]) for e in picked]
    if any(m is None for m in molecules):  # wiped since the species report was read
        raise ReactionRefused("a picked species no longer exists", 409)
    if any(m.archived for m in molecules):
        raise ReactionRefused(f"project {project} is archived", 409)
    shared_gates(picked)
    formula = sum((e["formula"] for e in reactants), Counter())
    if formula != sum((e["formula"] for e in products), Counter()):
        raise ReactionRefused("reactants and products do not contain the same atoms")
    charge = sum(e["charge"] for e in reactants)
    if charge != sum(e["charge"] for e in products):
        raise ReactionRefused("reactants and products do not have the same total charge")
    if species.has_metal(formula):
        raise ReactionRefused(NO_METALS)
    react_ms, prod_ms = [e["multiplicity"] for e in reactants], [e["multiplicity"] for e in products]
    allowed = species.allowed_multiplicities(react_ms, prod_ms)
    if not allowed:
        raise ReactionRefused("spin-forbidden: the reactant and product spins do not couple to a common total")
    if multiplicity is None:
        multiplicity = allowed[0]
    elif multiplicity not in allowed:
        raise ReactionRefused(f"multiplicity {multiplicity} is not one of the allowed {allowed}")
    return Checked(reactants, products, picked[0]["orca_version"], formula, charge, react_ms, prod_ms, allowed,
                   multiplicity)


def create_reaction(session: Session, settings: Settings, project: str, reactant_state_ids: Sequence[int],
                    product_state_ids: Sequence[int], multiplicity: Optional[int] = None,
                    mapped_smiles: Optional[str] = None, report: Optional[tuple] = None,
                    batch: Collection[int] = ()) -> TsReaction:
    """A new reaction at stage ``mapping`` with its host molecule and state; :class:`ReactionRefused` otherwise.
    *batch* holds the ids flushed earlier in the same all-or-nothing batch."""
    c = check_reaction(session, project, reactant_state_ids, product_state_ids, multiplicity, report)
    same = _same_reaction(session, project, reactant_state_ids, product_state_ids, c.multiplicity, mapped_smiles)
    if same is not None:
        what = (f"reactants {sorted(reactant_state_ids)}, products {sorted(product_state_ids)}, "
                f"multiplicity {c.multiplicity}{' and this mapping' if mapped_smiles else ''}")
        if same in batch:
            raise ReactionRefused(f"the same reaction ({what}) is listed earlier in this batch", 409)
        raise ReactionRefused(f"reaction {same} is this reaction already ({what}); retry or delete it instead", 409)
    first = session.get(MoleculeState, c.reactants[0]["state_id"])
    host = Molecule(smiles=">>".join(".".join(e["smiles"] for e in side) for side in (c.reactants, c.products)),
                    project_name=project, kind="ts")
    session.add(host)
    session.flush()
    # P4: GFN2-xTB from the start when g-xTB lacks an element.
    neb_level = "gxtb" if species.gxtb_covers(c.formula) else "gfn2"
    options = {"species_geometry_ids": {"reactants": [e["geometry_id"] for e in c.reactants],
                                        "products": [e["geometry_id"] for e in c.products]},
               "neb_level": neb_level}
    if mapped_smiles:
        options["mapped_smiles"] = mapped_smiles
    reaction = TsReaction(
        project_name=project, host_molecule_id=host.id, reactant_state_ids=json.dumps(list(reactant_state_ids)),
        product_state_ids=json.dumps(list(product_state_ids)), charge=c.charge, multiplicity=c.multiplicity,
        spin_sets_json=json.dumps({"reactants": _ms(c.react_ms), "products": _ms(c.prod_ms), "allowed": c.allowed}),
        orca_version=c.orca_version, neb_level=neb_level,
        options_json=json.dumps(options),
    )
    session.add(reaction)
    session.flush()
    source = state_metadata(first)
    metadata = {key: source[key] for key in _COPIED_METADATA if key in source}
    metadata.update(orca_version=c.orca_version, ts_reaction_id=reaction.id)
    session.add(MoleculeState(
        molecule_id=host.id, description="TS", multiplicity=c.multiplicity, charge=c.charge,
        metadata_json=json.dumps(metadata), confsearch_header_id=first.confsearch_header_id,
        optimization_header_id=first.optimization_header_id, singlepoint_header_id=first.singlepoint_header_id,
    ))
    session.flush()
    return reaction


def _same_reaction(session: Session, project: str, reactants: Sequence[int], products: Sequence[int],
                   multiplicity: int, mapped_smiles: Optional[str]) -> Optional[int]:
    """The id of *project*'s reaction from *reactants* to *products* at *multiplicity* and mapping, if any."""
    wanted = (tuple(sorted(reactants)), tuple(sorted(products)))
    for reaction in session.exec(select(TsReaction).where(TsReaction.project_name == project,
                                                          TsReaction.multiplicity == multiplicity)).all():
        if _sides(reaction) == wanted and reaction_options(reaction).get("mapped_smiles") == (mapped_smiles or None):
            return reaction.id
    return None


def _sides(reaction: TsReaction) -> tuple:
    return (tuple(sorted(json.loads(reaction.reactant_state_ids))),
            tuple(sorted(json.loads(reaction.product_state_ids))))


def existing_reactions(session: Session, project: str, reactants: Sequence[int]) -> dict:
    """{sorted product ids: {multiplicity: id}} of *project*'s unmapped reactions from *reactants*: what create refuses."""
    out: dict = {}
    for reaction in session.exec(select(TsReaction).where(TsReaction.project_name == project)
                                 .order_by(col(TsReaction.id))).all():
        sides = _sides(reaction)
        if sides[0] == tuple(sorted(reactants)) and not reaction_options(reaction).get("mapped_smiles"):
            out.setdefault(sides[1], {}).setdefault(reaction.multiplicity, reaction.id)
    return out


def _ms(multiplicities: list) -> list:
    return sorted(int(2 * s) + 1 for s in species.spin_set(multiplicities))


# -- the stage machine ---------------------------------------------------------

def advance_transition_states(session: Session, settings: Settings) -> None:
    """Move every live reaction on as far as its finished tasks allow."""
    live = session.exec(select(TsReaction).where(col(TsReaction.status).in_(LIVE))
                        .order_by(col(TsReaction.id))).all()
    if not live:
        return
    paused = paused_project_names(session)
    hosts = {r.id: session.get(Molecule, r.host_molecule_id) for r in live}
    runnable = [r for r in live if hosts[r.id] is None
                or not (hosts[r.id].archived or hosts[r.id].project_name in paused)]
    mapping_now = [r for r in runnable if r.stage == "mapping" and hosts[r.id] is not None][:MAPPINGS_PER_TICK]
    runnable = [r for r in runnable if r.stage != "mapping" or hosts[r.id] is None or r in mapping_now]
    # Mapping, endpoint builds, gates and IRC verdicts take RDKit time: all run before the write lock.
    prepared, mapped_for = {}, 0.0
    for reaction in runnable:
        if hosts[reaction.id] is None:
            prepared[reaction.id] = {}
            continue
        if reaction.stage == "mapping" and mapped_for >= MAPPING_BUDGET_S:
            continue  # the rest map next tick
        started = time.perf_counter()
        try:
            prepared[reaction.id] = _prepare(session, reaction)
        except SQLAlchemyError:
            raise
        except Exception as exc:  # noqa: BLE001 - recorded, so the locked pass fails it instead of recomputing
            logger.exception("TS preparation failed for reaction %d", reaction.id)
            prepared[reaction.id] = {"error": _internal(exc)}
        if reaction.stage == "mapping":
            mapped_for += time.perf_counter() - started
    if not prepared:
        return
    _begin_immediate(session)
    locked = time.perf_counter()
    # Rows read before the lock may be stale: an API delete or retry can land between the passes.
    session.expire_all()
    current = session.exec(select(TsReaction).where(col(TsReaction.id).in_(list(prepared)),
                                                    col(TsReaction.status).in_(LIVE))
                           .order_by(col(TsReaction.id))).all()
    host_ids = [r.host_molecule_id for r in current]
    alive = {m.id: m for m in session.exec(select(Molecule).where(col(Molecule.id).in_(host_ids))).all()}
    for reaction in current:
        pre = prepared[reaction.id]
        try:
            with session.begin_nested():
                if "error" in pre:
                    _fail(reaction, pre["error"])
                    session.add(reaction)
                else:
                    _advance(session, reaction, alive.get(reaction.host_molecule_id), pre)
        except SQLAlchemyError:
            raise  # the session is unusable; the step rolls back
        except Exception as exc:  # noqa: BLE001 - its writes are rolled back; failing it stops a retry loop
            logger.exception("TS step failed for reaction %d", reaction.id)
            with session.begin_nested():
                _fail(reaction, _internal(exc))
                session.add(reaction)
    session.flush()
    logger.debug("Step 4d held the write lock for %.3f s (%d reactions)", time.perf_counter() - locked,
                 len(current))


def _internal(exc: Exception) -> str:
    return f"internal error: {type(exc).__name__}: {exc}"


def _begin_immediate(session: Session) -> None:
    """Take SQLite's write lock (waiting out busy_timeout), so savepoints nest and no read must upgrade.

    The same as ``admin_ops.begin_write``; the engine does not import the API layer.
    """
    if session.get_bind().dialect.name != "sqlite":
        return
    connection = session.connection()
    if not connection.connection.dbapi_connection.in_transaction:
        connection.exec_driver_sql("BEGIN IMMEDIATE")


class _Ctx(NamedTuple):
    session: Session
    reaction: TsReaction
    state: MoleculeState
    tasks: list  # (task, inputs) of the host state, by id
    pre: dict  # _prepare's results


def _advance(session: Session, reaction: TsReaction, host: Optional[Molecule], pre: Optional[dict] = None) -> None:
    state = host_state(session, reaction) if host is not None else None
    if state is None:
        _fail(reaction, "the host molecule or its state is gone")
    pre = {} if pre is None else pre
    while reaction.status in LIVE:
        stage = reaction.stage
        _STAGE_FNS[stage](_Ctx(session, reaction, state, host_tasks(session, state), pre))
        if reaction.stage == stage:
            break
    _refresh(session, reaction, pre)
    session.add(reaction)


def _refresh(session: Session, reaction: TsReaction, pre: dict) -> None:
    """results_json: pass 1's payload (else the cached one) finished with the row as it now is; no reads."""
    from autodft.analysis import transition_states as analysis

    base = pre.get("payload")
    if base is None and reaction.results_json:
        base = json.loads(reaction.results_json) or None
    if base is None:
        if reaction.status == "successful":
            logger.warning("Reaction %d is done without collected results", reaction.id)
        return
    text = json.dumps(analysis.finish(base, reaction))
    if text != reaction.results_json:
        reaction.results_json = text


def _prepare(session: Session, reaction: TsReaction) -> dict:
    """The slow, read-only results the reaction's stage may need this tick (pass 1, no write lock)."""
    state = host_state(session, reaction)
    if state is None:
        return {}
    ctx = _Ctx(session, reaction, state, host_tasks(session, state), {})
    pre, stage = ctx.pre, reaction.stage
    if stage == "mapping":
        pre["map"] = _map(session, reaction)
        if not isinstance(pre["map"], str):
            pre[("build", None)] = pre["map"][1]
    elif stage == "endpoints":
        _prepare_endpoints(ctx)
    elif stage == "ts_opt":
        tasks, neb = _of(ctx, "ts_opt"), [t for t in _of(ctx, "neb") if t.status == TaskStatus.successful]
        if len(tasks) == 1 and tasks[0].status == TaskStatus.failed and neb:
            pre[("ci", neb[-1].id)] = _ci_text(session, neb[-1])
    elif stage in ("irc", "irc_lowest", "singlepoint"):
        irc = _of(ctx, stage) if stage != "singlepoint" else []
        if irc and not _open(irc[-1]):
            pre[("irc", irc[-1].id)] = irc_verdict(session, irc[-1], _mapping(reaction))
        sps = _of(ctx, "singlepoint")
        if stage == "irc_lowest" or (sps and not any(_open(t) for t in sps)):
            pre["lowest"] = lowest_conformer(ctx)
    _prepare_payload(ctx)
    return pre


def _prepare_payload(ctx: _Ctx) -> None:
    """The results payload, collected again when a task of the reaction was created or changed status."""
    from autodft.analysis import transition_states as analysis

    try:
        if analysis.stale(ctx.reaction, ctx.tasks):
            ctx.pre["payload"] = analysis.collect(ctx.session, ctx.reaction)
    except SQLAlchemyError:
        raise
    except Exception:  # noqa: BLE001 - a results bug must not move the stage work under the lock
        logger.exception("TS results failed for reaction %d", ctx.reaction.id)


def _prepare_endpoints(ctx: _Ctx) -> None:
    """Gates of the settled endpoint tasks and the Endpoints a new task would be built from."""
    m = _mapping(ctx.reaction)
    stretches = set()
    if m["kind"] == "1to1" or not _of(ctx, "endpoints"):
        stretches.add(None)
    roles = {"2to1": ["rc"], "1to2": ["pc"], "2to2": ["rc", "pc"]}.get(m["kind"], [])
    for role in roles:
        tasks = _of(ctx, "endpoints", role=role)
        if not tasks or _open(tasks[-1]):
            continue
        why = ctx.pre[("gate", tasks[-1].id)] = _endpoint_gate(ctx.session, tasks[-1], m)
        if why is not None and len(tasks) == 1:
            stretches.add(endpoints.RETRY_STRETCH)
        if why is None and role == "rc" and m["kind"] == "2to2" and not _of(ctx, "endpoints", role="pc"):
            stretches.add(_inputs(tasks[-1]).get("stretch"))
    for stretch in stretches:
        try:
            ctx.pre[("build", stretch)] = _build(ctx.session, ctx.reaction, stretch)
        except endpoints.EndpointError as exc:
            ctx.pre[("build", stretch)] = exc


def host_state(session: Session, reaction: TsReaction) -> Optional[MoleculeState]:
    """The TS state of *reaction*'s host molecule."""
    return session.exec(select(MoleculeState).where(MoleculeState.molecule_id == reaction.host_molecule_id)).first()


def host_tasks(session: Session, state: MoleculeState) -> list:
    """(task, inputs) of the host *state*, oldest first."""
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


def reaction_options(reaction: TsReaction) -> dict:
    return json.loads(reaction.options_json) if reaction.options_json else {}


def _species_xyz(session: Session, reaction: TsReaction) -> tuple[list, list]:
    ids = reaction_options(reaction).get("species_geometry_ids")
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


def _ends(ctx: _Ctx, stretch: Optional[float]) -> endpoints.Endpoints:
    """_build's result, prepared before the write lock when it could be."""
    found = ctx.pre.get(("build", stretch))
    if found is None:
        found = _build(ctx.session, ctx.reaction, stretch)
    if isinstance(found, Exception):
        raise found
    return found


def _build(session: Session, reaction: TsReaction, stretch: Optional[float] = None) -> endpoints.Endpoints:
    """The reaction's Endpoints under its stored mapping (never used for the 1->1 product end after storing it)."""
    m = _mapping(reaction)
    reactants, products = _species_xyz(session, reaction)
    found = mapping.MappingResult(m["mapping"], [tuple(e) for e in m["formed"]], [tuple(e) for e in m["broken"]],
                                  m["n_matches"], m["n_rearrangements"], m["truncated"])
    return endpoints.build(reactants, products, found, stretch)


def _pairs(bonds) -> list:
    return sorted([int(i), int(j)] for i, j in bonds)


def _map(session: Session, reaction: TsReaction):
    """(MappingResult, Endpoints), or the failure text; reads only."""
    try:
        reactants, products = _species_xyz(session, reaction)
        found = mapping.map_reaction(reactants, products, reaction_options(reaction).get("mapped_smiles"))
    except (mapping.MappingError, endpoints.EndpointError) as exc:
        return f"no mapping: {exc}"
    try:
        return found, endpoints.build(reactants, products, found)
    except endpoints.EndpointError as exc:
        return f"no endpoints: {exc}"


def _stage_mapping(ctx: _Ctx) -> None:
    reaction = ctx.reaction
    if "map" not in ctx.pre:
        return  # mapped before the write lock only
    result = ctx.pre["map"]
    if isinstance(result, str):
        _fail(reaction, result)
        return
    found, ends = result
    reaction.mapping_json = json.dumps({
        "kind": ends.kind, "mapping": [int(p) for p in found.mapping], "formed": _pairs(found.formed),
        "broken": _pairs(found.broken), "n_matches": found.n_matches, "n_rearrangements": found.n_rearrangements,
        "truncated": found.truncated, "reactant_bonds": _pairs(ends.reactant_bonds),
        "product_bonds": _pairs(ends.product_bonds), "reactant_fragments": ends.reactant_fragments,
        "product_fragments": ends.product_fragments,
    })
    reaction.active_bonds_json = json.dumps({
        "formed": _pairs(found.formed), "broken": _pairs(found.broken),
        "union": _pairs(ends.reactant_bonds | ends.product_bonds), "mode": None,
    })
    _to(reaction, "endpoints")


# -- endpoints -----------------------------------------------------------------

_LABELS = {"rc": "ts_reactant", "pc": "ts_product"}


def _endpoint_task(ctx: _Ctx, role: str, ends: endpoints.Endpoints, stretch: Optional[float],
                   rc: Optional[ComputationTask]) -> None:
    """One endpoint optimisation of *role* from *ends* (built at *stretch*); a 2->2 pc starts from the rc output."""
    start = rc.output_geometry_id if rc is not None else _new_geometry(ctx, ends.start, "ts_start").id
    constraints = ends.pc_constraints if ends.kind == "2to2" and role == "pc" else ends.constraints
    inputs = {"role": role, "constraints": [list(c) for c in constraints]}
    if stretch is not None:
        inputs["stretch"] = stretch
    # xTB stages ignore the header text (job_input); the optimisation header is a placeholder.
    _new_task(ctx, TaskType.ts_endpoints, "endpoints", ctx.state.optimization_header_id, start, **inputs)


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


def _endpoint_step(ctx: _Ctx, role: str, m: dict, rc: Optional[ComputationTask] = None,
                   ends: Optional[endpoints.Endpoints] = None) -> Optional[ComputationTask]:
    """Run *role*'s optimisation (one retry at 3.5 Å); its passing task, or None while open or failed.

    *ends*: the Endpoints already built at the default stretch, if any.
    """
    tasks = _of(ctx, "endpoints", role=role)
    if not tasks:
        stretch = _inputs(rc).get("stretch") if rc is not None else None
        if ends is None or stretch is not None:
            ends = _ends(ctx, stretch)
        _endpoint_task(ctx, role, ends, stretch, rc)
        return None
    last = tasks[-1]
    if _open(last):
        return None
    key = ("gate", last.id)
    why = ctx.pre[key] if key in ctx.pre else _endpoint_gate(ctx.session, last, m)
    if why is None:
        return last
    if len(tasks) == 1:
        stretch = endpoints.RETRY_STRETCH
        _endpoint_task(ctx, role, _ends(ctx, stretch), stretch, rc)
        return None
    _fail(ctx.reaction, f"endpoints failed: {why}")
    return None


def _stage_endpoints(ctx: _Ctx) -> None:
    try:
        _endpoints(ctx)
    except endpoints.EndpointError as exc:
        _fail(ctx.reaction, f"no endpoints: {exc}")


def _endpoints(ctx: _Ctx) -> None:
    m = _mapping(ctx.reaction)
    kind = m["kind"]
    if kind == "1to1":
        # Stored once; the aligned product end is never rebuilt from the mapping (E4).
        ends = _ends(ctx, None)
        _new_geometry(ctx, ends.reactant, "ts_reactant")
        _new_geometry(ctx, ends.product, "ts_product")
        _to(ctx.reaction, "neb")
        return
    if kind in ("2to1", "1to2"):
        role, ends = ("rc" if kind == "2to1" else "pc"), None
        if not _of(ctx, "endpoints"):
            # The side as is: the product of 2->1 in reactant order, the reactant of 1->2.
            ends = _ends(ctx, None)
            fixed = "pc" if role == "rc" else "rc"
            _new_geometry(ctx, ends.product if fixed == "pc" else ends.reactant, _LABELS[fixed])
        if _endpoint_step(ctx, role, m, ends=ends) is not None:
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
        flat = ts_parser.NEB_FLAT in failed_checks(reason)
        _fail(reaction, "NEB path is flat: no barrier at xTB" if flat
              else f"NEB-TS failed: {_failure(ctx.session, last)}")
        return
    # P5: once at GFN2-xTB between the same ends.
    reaction.neb_level = "gfn2"
    _touch(reaction)
    _new_task(ctx, TaskType.ts_neb, "neb", last.header_id, last.input_geometry_id, role="neb",
              product_geometry_id=_inputs(last)["product_geometry_id"], level="gfn2")


def _built_on(ctx: _Ctx, stage: str, what: str) -> Optional[ComputationTask]:
    """The latest successful task of an earlier *stage*; None while one is open (re-run), else the reaction fails."""
    tasks = _of(ctx, stage)
    done = [t for t in tasks if t.status == TaskStatus.successful]
    if done:
        return done[-1]
    if not any(_open(t) for t in tasks):
        _fail(ctx.reaction, f"the {what} this stage builds on is gone")
    return None


def _neb(ctx: _Ctx) -> Optional[ComputationTask]:
    return _built_on(ctx, "neb", "NEB")


def _ci_text(session: Session, neb: ComputationTask) -> str:
    job = results.latest_successful_job(session, neb.id)
    try:
        return (Path(job.job_path) / NEB_CI_XYZ).read_text(encoding="utf-8") if job and job.job_path else ""
    except OSError:
        return ""


def _ci_geometry(ctx: _Ctx, neb: ComputationTask, text: Optional[str] = None) -> Optional[int]:
    text = _ci_text(ctx.session, neb) if text is None else text
    return _new_geometry(ctx, text, "ts_ci").id if text.strip() else None


def _stage_ts_opt(ctx: _Ctx) -> None:
    tasks = _of(ctx, "ts_opt")
    neb = _neb(ctx)
    if neb is None:
        return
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
    ci = _ci_geometry(ctx, neb, ctx.pre.get(("ci", neb.id)))
    if ci is None:
        _fail(ctx.reaction, f"OptTS failed and the NEB kept no climbing image: {_failure(ctx.session, last)}")
        return
    _new_task(ctx, TaskType.ts_opt, "ts_opt", ctx.state.optimization_header_id, ci, role="ts", conformer=0,
              from_task=neb.id, geometry="ci")


def _ts0(ctx: _Ctx) -> Optional[ComputationTask]:
    """The stage-4 OptTS: conformer 0."""
    return _built_on(ctx, "ts_opt", "stage-4 OptTS")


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
    key = ("irc", tasks[-1].id)
    ctx.reaction.flag = ctx.pre[key] if key in ctx.pre else irc_verdict(ctx.session, tasks[-1], _mapping(ctx.reaction))
    return True


def _stage_irc(ctx: _Ctx) -> None:
    _start_singlepoints(ctx)
    ts0 = _ts0(ctx)
    if ts0 is not None and _irc_step(ctx, "irc", ts0, 0):
        _to(ctx.reaction, "confsearch")


# -- TS conformers -------------------------------------------------------------

def _goat_header_id(session: Session, state: MoleculeState) -> int:
    """The species' confsearch header, else the seeded g-xTB GOAT one (P8)."""
    if state.confsearch_header_id is not None:
        return state.confsearch_header_id
    from autodft.engine.entrypoint_processor import get_or_create_header
    from autodft.qm.orca.defaults import DEFAULT_HEADER_CONFSEARCH

    return get_or_create_header(session, DEFAULT_HEADER_CONFSEARCH, kind="confsearch", live_first=True).id


def _stage_confsearch(ctx: _Ctx) -> None:
    _start_singlepoints(ctx)
    tasks = _of(ctx, "confsearch")
    if not tasks:
        ts0 = _ts0(ctx)
        if ts0 is not None:
            _new_task(ctx, TaskType.ts_confsearch, "confsearch", _goat_header_id(ctx.session, ctx.state),
                      ts0.output_geometry_id, role="confsearch")
        return
    if not _open(tasks[-1]):
        # A failed GOAT leaves conformer 0 alone.
        _to(ctx.reaction, "conf_opt")


def _rmsd(a: str, b: str) -> float:
    return endpoints.settled_rmsd(a, b)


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
    _start_singlepoints(ctx)
    tasks = _of(ctx, "conf_opt")
    if not tasks:
        goats = _of(ctx, "confsearch")
        ts0 = _ts0(ctx)
        if ts0 is None or (goats and _open(goats[-1])):
            return
        rows = ctx.session.exec(select(MoleculeGeometry).where(MoleculeGeometry.origin_task_id == goats[-1].id)).all() \
            if goats and goats[-1].status == TaskStatus.successful else []
        picked = pick_conformers(ctx.session.get(MoleculeGeometry, ts0.output_geometry_id).xyz_data, rows,
                                 N_CONFORMERS - 1, WINDOW)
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
        if not any(energy is not None and e is not None and abs(energy - e) * HARTREE_TO_KCAL < DEDUP_KCAL
                   and _rmsd(xyz, x) < DEDUP_RMSD for _, x, e in kept):
            kept.append((key, xyz, energy))
    return [key for key, _, _ in kept]


def _start_singlepoints(ctx: _Ctx) -> bool:
    """A singlepoint for each finished OptTS conformer not a duplicate of one that has one; True if any was made."""
    if _ts0(ctx) is None:
        return False
    started = {_inputs(t)["conformer"] for t in _of(ctx, "singlepoint")}
    opts = dict(_conformer_opts(ctx))
    geoms = {n: ctx.session.get(MoleculeGeometry, t.output_geometry_id) for n, t in opts.items()}
    entries = [(n, geoms[n].xyz_data, geoms[n].energy) for n in sorted(started & opts.keys())]
    entries += [(n, geoms[n].xyz_data, geoms[n].energy) for n in sorted(opts.keys() - started)]
    new = [n for n in dedup(entries) if n not in started]
    for n in new:
        _new_task(ctx, TaskType.ts_singlepoint, "singlepoint", ctx.state.singlepoint_header_id,
                  opts[n].output_geometry_id, depends_on=opts[n].id, role="sp", conformer=n, from_task=opts[n].id)
    return bool(new)


def _stage_singlepoint(ctx: _Ctx) -> None:
    if _start_singlepoints(ctx):
        return
    tasks = _of(ctx, "singlepoint")
    if not tasks:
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
    lowest = ctx.pre["lowest"] if "lowest" in ctx.pre else lowest_conformer(ctx)
    # D13: a second IRC only when a conformer beats the stage-4 TS; its verdict is the one on record.
    if lowest is None or lowest[0] == 0 or _irc_step(ctx, "irc_lowest", lowest[1], lowest[0]):
        _to(ctx.reaction, "done")


def _stage_done(ctx: _Ctx) -> None:
    # _advance finishes results_json after the stage loop.
    ctx.reaction.status = "successful"
    _touch(ctx.reaction)
    logger.info("Reaction %d done", ctx.reaction.id)


_STAGE_FNS: dict[str, Callable[[_Ctx], None]] = {
    "mapping": _stage_mapping, "endpoints": _stage_endpoints, "neb": _stage_neb, "ts_opt": _stage_ts_opt,
    "irc": _stage_irc, "confsearch": _stage_confsearch, "conf_opt": _stage_conf_opt,
    "singlepoint": _stage_singlepoint, "irc_lowest": _stage_irc_lowest, "done": _stage_done,
}
