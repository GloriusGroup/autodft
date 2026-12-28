"""Transition-state results: barriers, the per-reaction payload cached in ``results_json``, the workbook.

A payload is collected (:func:`collect`: reads records, job folders and the NEB profile) and then
finished (:func:`finish`: the row's stage, status and flag, the reported TS and the barriers; no
reads). The engine collects before its write lock and finishes under it.
"""

from __future__ import annotations

import json
import math
from io import BytesIO
from pathlib import Path
from typing import NamedTuple, Optional, Sequence

import numpy as np
from openpyxl import Workbook
from sqlmodel import Session, col, select

from autodft.analysis.photophysics_export import _sheet
from autodft.analysis.units import HARTREE_TO_KCAL, R_KCAL
from autodft.engine import photophysics
from autodft.engine import transition_states as engine
from autodft.extraction import results
from autodft.models import (
    ComputationHeader, ComputationJob, ComputationTask, Molecule, MoleculeGeometry, MoleculeState, TaskStatus,
)
from autodft.models.state import state_metadata
from autodft.models.ts_reaction import TsReaction
from autodft.qm.orca import ts_parser
from autodft.qm.orca.advanced import effective_header
from autodft.qm.orca.blocks import _SOLVATION_RE
from autodft.ts import mapping

HARTREE_KCAL = HARTREE_TO_KCAL
TEMPERATURE = 298.15  # K
# 1 atm -> 1 M: RT ln(24.46) per species (D17); 24.46 L/mol is an ideal gas at 1 atm and 298.15 K.
STANDARD_STATE_KCAL = R_KCAL * TEMPERATURE * math.log(24.46)
NEB_INTERP = "input.final.interp"
# What an export copies of a ts_* job folder.
FILE_PATTERNS = ("input.inp", "output.out", "*.xyz", "*.interp")
WARN_GOAT = "The TS conformer search (GOAT) failed: only the stage-4 TS was kept."
WARN_GFN2 = "The NEB ran at GFN2-xTB (g-xTB fallback): its guess and profile are GFN2-xTB."
WARN_SPECIES = "A species' reported conformer is no longer the one the reaction was built on."


class Energies(NamedTuple):
    """E(sp) and G = E(sp) + (G - E(el)) in Eh; None when missing."""

    e: Optional[float]
    g: Optional[float]


# -- barriers ------------------------------------------------------------------

def _sum(values: Sequence[Optional[float]]) -> Optional[float]:
    return None if any(v is None for v in values) else sum(values)


def _diff(top: Optional[float], bottom: Optional[float]) -> Optional[float]:
    return top - bottom if top is not None and bottom is not None else None


def _entry(de: Optional[float], dg: Optional[float], extra: int, solvated: bool) -> dict:
    """One direction: ΔE, raw ΔG and ΔG with *extra* species' standard-state term (solvated only)."""
    correction = -extra * STANDARD_STATE_KCAL if solvated and extra else 0.0
    kcal = (lambda v: v * HARTREE_KCAL if v is not None else None)
    return {
        "dE_eh": de, "dE_kcal": kcal(de),
        "dG_raw_eh": dg, "dG_raw_kcal": kcal(dg),
        "dG_eh": dg + correction / HARTREE_KCAL if dg is not None else None,
        "dG_kcal": kcal(dg) + correction if dg is not None else None,
        "correction_kcal": correction,
    }


def barriers(ts: Energies, reactants: Sequence[Energies], products: Sequence[Energies], solvated: bool) -> dict:
    """ΔE‡ and ΔG‡ forward and reverse and ΔE_r, ΔG_r from the separated species (D16).

    ΔG gets RT ln(24.46) per species beyond one on the lower side when *solvated* (D17); ΔE never.
    """
    e_r, e_p = _sum([s.e for s in reactants]), _sum([s.e for s in products])
    g_r, g_p = _sum([s.g for s in reactants]), _sum([s.g for s in products])
    return {
        "solvated": solvated, "temperature_k": TEMPERATURE,
        "standard_state_kcal": STANDARD_STATE_KCAL if solvated else 0.0,
        "forward": _entry(_diff(ts.e, e_r), _diff(ts.g, g_r), len(reactants) - 1, solvated),
        "reverse": _entry(_diff(ts.e, e_p), _diff(ts.g, g_p), len(products) - 1, solvated),
        "reaction": _entry(_diff(e_p, e_r), _diff(g_p, g_r), len(reactants) - len(products), solvated),
    }


def solvated(session: Session, state: MoleculeState) -> bool:
    """Whether the family's rendered opt or sp header has CPCM/SMD."""
    meta = state_metadata(state)
    for header_id, stage in ((state.optimization_header_id, "optimization"),
                             (state.singlepoint_header_id, "singlepoint")):
        header = session.get(ComputationHeader, header_id) if header_id is not None else None
        if header is not None and _SOLVATION_RE.search(effective_header(header.header_text, meta, stage)):
            return True
    return False


# -- collect -------------------------------------------------------------------

def task_signature(tasks: list) -> list:
    """``[task id, status]`` of the host's tasks; a payload is collected again when it changes."""
    return [[t.id, t.status.value] for t, _ in tasks]


def stale(reaction: TsReaction, tasks: list) -> bool:
    """Whether the cached payload predates a task's creation or status change."""
    cached = json.loads(reaction.results_json) if reaction.results_json else None
    if not cached:
        return True
    return [[t["task_id"], t["status"]] for t in cached.get("tasks", [])] != task_signature(tasks)


def export_job(session: Session, task: ComputationTask) -> Optional[ComputationJob]:
    """The job a settled task's files come from: its latest successful, or a failed task's latest."""
    if task.status == TaskStatus.successful:
        return results.latest_successful_job(session, task.id)
    if task.status == TaskStatus.failed:
        return session.exec(select(ComputationJob).where(ComputationJob.task_id == task.id)
                            .order_by(col(ComputationJob.attempt).desc(), col(ComputationJob.id).desc())).first()
    return None


def job_files(job_path: Optional[str]) -> list[str]:
    """The exported files present in a job folder."""
    if not job_path or not Path(job_path).is_dir():
        return []
    return sorted({p.name for pattern in FILE_PATTERNS for p in Path(job_path).glob(pattern) if p.is_file()})


def _species(session: Session, state_ids: list, pinned: list) -> list:
    out = []
    for k, state_id in enumerate(state_ids):
        state = session.get(MoleculeState, state_id)
        molecule = session.get(Molecule, state.molecule_id) if state is not None else None
        entry = {"state_id": state_id, "molecule_id": None, "smiles": None, "description": None,
                 "multiplicity": None, "charge": None, "conformer": None, "opt_task_id": None,
                 "e_sp": None, "g": None, "pinned": False}
        if molecule is not None:
            pick = photophysics.reported_intact(session, molecule, state)[0]
            opt = session.get(ComputationTask, pick.opt_task_id) if pick is not None else None
            entry.update(molecule_id=molecule.id, smiles=molecule.smiles, description=state.description,
                         multiplicity=state.multiplicity, charge=state.charge)
            if pick is not None:
                entry.update(conformer=pick.conformer_index, opt_task_id=pick.opt_task_id,
                             e_sp=pick.e_singlepoint, g=pick.e_combined,
                             pinned=opt is not None and k < len(pinned) and opt.output_geometry_id == pinned[k])
        out.append(entry)
    return out


def _xyz(session: Session, geometry_id: Optional[int]) -> Optional[str]:
    geom = session.get(MoleculeGeometry, geometry_id) if geometry_id is not None else None
    return geom.xyz_data if geom is not None else None


def _symbols(xyz: str) -> list:
    lines = xyz.strip().splitlines()
    return [row.split()[0] for row in lines[2:2 + int(lines[0])]]


def _bond_lengths(xyz: Optional[str], bonds: dict) -> list:
    if not xyz:
        return []
    coords, symbols = engine._coords(xyz), _symbols(xyz)
    return [{"atoms": [i, j], "label": f"{symbols[i]}{i + 1}-{symbols[j]}{j + 1}", "kind": kind,
             "length": round(float(np.linalg.norm(coords[i] - coords[j])), 4)}
            for kind in ("formed", "broken") for i, j in bonds.get(kind, [])]


def _neb(session: Session, tasks: list) -> Optional[dict]:
    done = [t for t, i in tasks if i.get("stage") == "neb" and t.status == TaskStatus.successful]
    job = results.latest_successful_job(session, done[-1].id) if done else None
    profile = ts_parser.read_interp(Path(job.job_path) / NEB_INTERP) if job is not None and job.job_path else None
    if profile is None:
        return None
    images = [[round(f, 4), round(e * HARTREE_KCAL, 3)] for f, _, e in profile.images]
    top = max(e for _, e in images)
    return {"task_id": done[-1].id, "level": engine._inputs(done[-1]).get("level"),
            "barrier_kcal": top, "reverse_kcal": top - images[-1][1], "images": images,
            "interp": [[round(f, 4), round(e * HARTREE_KCAL, 3)] for f, _, e in profile.interp]}


def _irc(session: Session, task: ComputationTask, m: Optional[dict]) -> dict:
    verdict = None
    if task.status in (TaskStatus.successful, TaskStatus.failed):
        verdict = (engine.irc_verdict(session, task, m) if m else "IRC failed") or "ok"
    return {"task_id": task.id, "stage": engine._inputs(task).get("stage"), "status": task.status.value,
            "verdict": verdict}


def _conformers(session: Session, reaction: TsReaction, tasks: list) -> list:
    bonds = json.loads(reaction.active_bonds_json) if reaction.active_bonds_json else {}
    m = json.loads(reaction.mapping_json) if reaction.mapping_json else None
    stage4 = [t for t, i in tasks if i.get("stage") == "ts_opt"]
    done4 = [t for t in stage4 if t.status == TaskStatus.successful]
    opts = ([(0, (done4 or stage4)[-1])] if stage4 else []) + \
        [(i["conformer"], t) for t, i in tasks if i.get("stage") == "conf_opt"]
    sps = {i["conformer"]: t for t, i in tasks if i.get("stage") == "singlepoint"}
    ircs = {i.get("conformer"): t for t, i in tasks if i.get("stage") in ("irc", "irc_lowest")}
    xyz0 = None
    out = []
    for n, opt in opts:
        ok = opt.status == TaskStatus.successful
        record = (results.for_task(session, opt) or {}) if ok else {}
        sp = sps.get(n)
        sp_record = (results.for_task(session, sp) or {}) if sp is not None and \
            sp.status == TaskStatus.successful else {}
        xyz = _xyz(session, opt.output_geometry_id) if ok else None
        if n == 0:
            xyz0 = xyz
        imaginary = record.get("imaginary") or []
        modes = record.get("imaginary_modes") or []
        e_sp, correction = sp_record.get("energy"), record.get("free_energy_correction")
        rmsd = None
        if xyz and xyz0:
            try:
                rmsd = round(mapping.rmsd_aligned(engine._coords(xyz), engine._coords(xyz0)), 4)
            except ValueError:
                pass
        out.append({
            "conformer": n, "ts_opt_task_id": opt.id, "stage": engine._inputs(opt).get("stage"),
            "status": opt.status.value, "geometry_id": opt.output_geometry_id if ok else None,
            "e_opt": record.get("energy"), "free_energy_correction": correction,
            "sp_task_id": sp.id if sp is not None else None, "sp_status": sp.status.value if sp is not None else None,
            "e_sp": e_sp, "g": e_sp + correction if e_sp is not None and correction is not None else None,
            "imaginary_cm": min(imaginary) if imaginary else None, "imaginary": imaginary,
            "ts_character": record.get("ts_character"), "active_bonds": _bond_lengths(xyz, bonds),
            "mode": [[round(x, 4) for x in row] for row in modes[0]] if modes else None,
            "rmsd": rmsd, "duplicate": ok and bool(sps) and sp is None,
            "irc": _irc(session, ircs[n], m) if n in ircs else None, "xyz": xyz,
        })
    return out


def collect(session: Session, reaction: TsReaction) -> dict:
    """The reaction's results as of its tasks now: species, TS conformers, NEB profile and files."""
    state = engine.host_state(session, reaction)
    tasks = engine.host_tasks(session, state) if state is not None else []
    pinned = engine.reaction_options(reaction).get("species_geometry_ids") or {}
    reactant_ids, product_ids = json.loads(reaction.reactant_state_ids), json.loads(reaction.product_state_ids)
    m = json.loads(reaction.mapping_json) if reaction.mapping_json else {}
    listed = []
    for task, inputs in tasks:
        job = export_job(session, task)
        listed.append({"task_id": task.id, "status": task.status.value, "type": task.task_type.value,
                       "stage": inputs.get("stage"), "role": inputs.get("role"),
                       "conformer": inputs.get("conformer"), "files": job_files(job.job_path if job else None)})
    host = session.get(Molecule, reaction.host_molecule_id)
    return {
        "reaction_id": reaction.id, "project": reaction.project_name,
        "reaction": host.smiles if host is not None else None,
        "kind": m.get("kind") or f"{len(reactant_ids)}to{len(product_ids)}",
        "orca_version": reaction.orca_version, "charge": reaction.charge, "multiplicity": reaction.multiplicity,
        "active_bonds": {k: v for k, v in json.loads(reaction.active_bonds_json or "{}").items()
                         if k in ("formed", "broken")},
        "solvated": solvated(session, state) if state is not None else False,
        "species": {"reactants": _species(session, reactant_ids, pinned.get("reactants", [])),
                    "products": _species(session, product_ids, pinned.get("products", []))},
        "conformers": _conformers(session, reaction, tasks),
        "neb": _neb(session, tasks),
        "tasks": listed,
    }


# -- finish --------------------------------------------------------------------

def _reported(conformers: list) -> Optional[dict]:
    """The lowest-G TS conformer whose OptTS passed and singlepoint finished (sp order breaks ties)."""
    best = None
    for c in sorted(conformers, key=lambda c: c["sp_task_id"] or 0):
        if c["status"] == "successful" and c["g"] is not None and (best is None or c["g"] < best["g"]):
            best = c
    return best


def finish(payload: dict, reaction: TsReaction) -> dict:
    """*payload* with *reaction*'s stage, status and flag, the reported TS, the barriers and warnings."""
    out = {**payload, "stage": reaction.stage, "status": reaction.status, "flag": reaction.flag,
           "error": reaction.error, "neb_level": reaction.neb_level}
    reported = _reported(payload["conformers"])
    out["conformers"] = [{**c, "reported": reported is not None and c["conformer"] == reported["conformer"]}
                         for c in payload["conformers"]]
    out["reported_conformer"] = reported["conformer"] if reported is not None else None
    out["irc"] = reported["irc"] if reported is not None else None
    sides = payload["species"]
    out["barriers"], out["no_barrier"] = None, None
    if reaction.flag:
        out["no_barrier"] = reaction.flag
    elif reported is None:
        out["no_barrier"] = "no TS conformer has a free energy yet"
    elif (reported["irc"] or {}).get("verdict") != "ok":
        out["no_barrier"] = "the IRC of the reported TS has not confirmed it yet"
    else:
        out["barriers"] = barriers(Energies(reported["e_sp"], reported["g"]),
                                   [Energies(s["e_sp"], s["g"]) for s in sides["reactants"]],
                                   [Energies(s["e_sp"], s["g"]) for s in sides["products"]], payload["solvated"])
    warnings = []
    if any(t["stage"] == "confsearch" and t["status"] == "failed" for t in payload["tasks"]):
        warnings.append(WARN_GOAT)
    if reaction.neb_level == "gfn2":
        warnings.append(WARN_GFN2)
    if any(not s["pinned"] for side in sides.values() for s in side):
        warnings.append(WARN_SPECIES)
    out["warnings"] = warnings
    return out


def reaction_payload(session: Session, reaction: TsReaction) -> dict:
    """The reaction's results payload, as cached in ``results_json``."""
    return finish(collect(session, reaction), reaction)


def project_reactions(session: Session, project: str) -> list[tuple[TsReaction, Optional[Molecule]]]:
    """(reaction, host) of *project*, by id."""
    rows = session.exec(select(TsReaction).where(TsReaction.project_name == project)
                        .order_by(col(TsReaction.id))).all()
    return [(r, session.get(Molecule, r.host_molecule_id)) for r in rows]


def freeze(session: Session, project: str) -> int:
    """Store a fresh payload in every unarchived reaction of *project* (before Export and Delete); flushes."""
    # All collected before the first write, so the write lock is not held across the reads.
    fresh = [(reaction, reaction_payload(session, reaction)) for reaction, host in project_reactions(session, project)
             if host is not None and not host.archived and not raw_data_gone(session, reaction)]
    for reaction, payload in fresh:
        reaction.results_json = json.dumps(payload)
        session.add(reaction)
    session.flush()
    return len(fresh)


def settled_jobs(session: Session, reaction: TsReaction) -> list:
    """(task, inputs, job with a job_path) of the host's settled tasks; empty without a host state."""
    state = engine.host_state(session, reaction)
    out = []
    for task, inputs in engine.host_tasks(session, state) if state is not None else []:
        job = export_job(session, task)
        if job is not None and job.job_path:
            out.append((task, inputs, job))
    return out


def raw_data_gone(session: Session, reaction: TsReaction) -> bool:
    """Whether the reaction has job folders and none of them is left (a cut-short archive)."""
    jobs = settled_jobs(session, reaction)
    return bool(jobs) and not any(Path(job.job_path).is_dir() for _, _, job in jobs)


# -- workbook ------------------------------------------------------------------

def _k(entry: Optional[dict], key: str):
    return entry.get(key) if entry else None


SHEETS = (
    ("Reactions", ("reaction_id", "reaction", "kind", "stage", "status", "flag", "error", "neb_level",
                   "orca_version", "charge", "multiplicity", "solvated", "reported_conformer", "imaginary_cm",
                   "ts_character", "irc_verdict", "dE_fwd_kcal", "dG_fwd_kcal", "dG_fwd_raw_kcal",
                   "dE_rev_kcal", "dG_rev_kcal", "dG_rev_raw_kcal", "dE_r_kcal", "dG_r_kcal", "dG_r_raw_kcal",
                   "standard_state_kcal", "neb_barrier_kcal", "no_barrier", "warnings")),
    ("Species", ("reaction_id", "side", "smiles", "description", "state_id", "multiplicity", "charge",
                 "conformer", "opt_task_id", "E_sp_Eh", "G_Eh")),
    ("TS conformers", ("reaction_id", "conformer", "status", "reported", "duplicate", "ts_opt_task_id",
                       "sp_task_id", "E_sp_Eh", "G_Eh", "imaginary_cm", "ts_character", "active_bonds_A",
                       "rmsd_A", "irc_verdict")),
)


def _rows(p: dict):
    b = p.get("barriers") or {}
    reported = next((c for c in p["conformers"] if c.get("reported")), None)
    yield "Reactions", [(
        p["reaction_id"], p["reaction"], p["kind"], p["stage"], p["status"], p["flag"], p["error"],
        p["neb_level"], p["orca_version"], p["charge"], p["multiplicity"], p["solvated"],
        p["reported_conformer"], _k(reported, "imaginary_cm"), _k(reported, "ts_character"),
        _k(p.get("irc"), "verdict"),
        *(_k(b.get(d), k) for d in ("forward", "reverse", "reaction") for k in ("dE_kcal", "dG_kcal", "dG_raw_kcal")),
        b.get("standard_state_kcal"), _k(p.get("neb"), "barrier_kcal"), p["no_barrier"],
        " | ".join(p["warnings"]),
    )]
    yield "Species", [(p["reaction_id"], side[:-1], s["smiles"], s["description"], s["state_id"],
                       s["multiplicity"], s["charge"], s["conformer"], s["opt_task_id"], s["e_sp"], s["g"])
                      for side in ("reactants", "products") for s in p["species"][side]]
    yield "TS conformers", [(p["reaction_id"], c["conformer"], c["status"], c.get("reported"), c["duplicate"],
                             c["ts_opt_task_id"], c["sp_task_id"], c["e_sp"], c["g"], c["imaginary_cm"],
                             c["ts_character"],
                             "; ".join(f"{a['label']} {a['kind']} {a['length']:.3f}" for a in c["active_bonds"]),
                             c["rmsd"], _k(c["irc"], "verdict"))
                            for c in p["conformers"]]


def build_xlsx(payloads: list) -> bytes:
    """One row per reaction, its species and its TS conformers."""
    rows: dict[str, list] = {title: [] for title, _ in SHEETS}
    for p in payloads:
        for title, found in _rows(p):
            rows[title].extend(found)
    wb = Workbook()
    wb.remove(wb.active)
    for title, header in SHEETS:
        _sheet(wb, title, header, rows[title])
    buffer = BytesIO()
    wb.save(buffer)
    return buffer.getvalue()
