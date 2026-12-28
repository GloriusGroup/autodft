"""Transition-state reactions: each ts_* task's job input and stored outputs.

A reaction's tasks hang off its host state, whose metadata holds ``ts_reaction_id``.
``TsReaction.active_bonds_json`` is ``{"formed": [[i, j], ...], "broken": [...],
"union": [...], "mode": [i, j] | null}`` (0-based, reactant order). A task's
``inputs_json`` carries its role: ``ts_endpoints`` ``{"role": "rc" | "pc",
"constraints": [["B", i, j, r], ...], "level"?}``, ``ts_neb`` ``{"product_geometry_id",
"level"?}``, ``ts_irc`` ``{"from_task"?}`` (default: the input geometry's task).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
from sqlmodel import Session

from autodft.config import Settings
from autodft.extraction import results
from autodft.models import ComputationTask, MoleculeGeometry, MoleculeState, TaskType
from autodft.models.state import state_metadata
from autodft.models.ts_reaction import TsReaction
from autodft.qm.orca import ts_inputs, ts_parser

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
