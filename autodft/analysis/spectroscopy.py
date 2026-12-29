"""UV/Vis, IR, NMR and ESD results, per molecule, for the photophysics view.

Only molecules submitted with the UV/Vis, IR or NMR category are analysed. The
project view carries one summary per molecule; a single molecule's view adds
the sticks (transitions / modes) with their weights. Broadening is left to
the caller, so line widths change without re-parsing anything.
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

from sqlmodel import Session, col, select

from autodft import categories
from autodft.analysis.units import BOLTZMANN_HARTREE, HARTREE_TO_KCAL
from autodft.db import get_session
from autodft.engine import conformer_selection
from autodft.extraction import results
from autodft.models import ComputationTask, Molecule, MoleculeGeometry, MoleculeState, TaskStatus, TaskType
from autodft.models.molecule import species
from autodft.models.state import metadata_value, state_metadata
from autodft.paths import export_dir, safe_subdirectory
from autodft.qm.orca.spectra_parser import IRMode

logger = logging.getLogger(__name__)

ROOM_TEMPERATURE = 298.15
# 2: duplicate conformers weighed once. Older frozen payloads are reweighed on read where their records allow.
FROZEN_VERSION = 2
# The Boltzmann-averaged blocks of a molecule entry.
AVERAGED = ("uvvis", "ir", "nmr", "nbo")


def boltzmann_weights(
    energies: list[Optional[float]], temperature: float = ROOM_TEMPERATURE,
    degeneracies: Optional[list[int]] = None,
) -> list[float]:
    """Normalised populations g_i exp(-E_i/kT) for *energies* in Hartree.

    A conformer without an energy gets no weight; if none has one, all are
    weighted by their degeneracy alone (equally without degeneracies).
    """
    if not energies:
        return []
    g = degeneracies if degeneracies is not None else [1] * len(energies)
    known = [e for e in energies if e is not None]
    if not known:
        return [d / sum(g) for d in g]
    lowest = min(known)
    kt = BOLTZMANN_HARTREE * temperature
    raw = [d * math.exp(-(e - lowest) / kt) if e is not None else 0.0 for e, d in zip(energies, g)]
    total = sum(raw)
    return [r / total for r in raw]


OPEN = (TaskStatus.created, TaskStatus.pending)


@dataclass
class Conformer:
    """One S0 optimisation, its outputs read once."""

    conformer_index: Optional[int]  # None unless the optimisation succeeded
    opt: ComputationTask
    e_singlepoint: Optional[float] = None
    e_combined: Optional[float] = None
    ir_modes: Optional[list[IRMode]] = None
    energy_pending: bool = False  # its energy singlepoint is still to come
    degeneracy: int = 1  # GOAT's, from the conformer geometry the optimisation started from
    connectivity_ok: Optional[bool] = None  # the optimisation's stored bond check; None when unchecked
    sp_record: Optional[dict] = None  # the energy singlepoint's own record, read once
    note: Optional[str] = None  # results.exclusion() of the optimisation
    xyz: Optional[str] = None  # the optimised geometry


def conformer_pool(
    session: Session, state: MoleculeState, ir: bool = False, sp_require: Iterable[str] = (),
) -> list[Conformer]:
    """Every optimisation of *state*; the successful ones carry their conformer number.

    A successful one has its output read once (G - E(el), and the IR modes
    when *ir*) and its energy singlepoint read once -- *sp_require* lets a
    caller that needs more than the energy from that same record (e.g. NBO's
    natural charges) ask for it here instead of reading it again itself.
    """
    opts = session.exec(
        select(ComputationTask).where(
            ComputationTask.state_id == state.id,
            ComputationTask.task_type == TaskType.optimization,
        ).order_by(col(ComputationTask.id))
    ).all()
    starts = {
        g.id: g.degeneracy for g in session.exec(
            select(MoleculeGeometry).where(
                col(MoleculeGeometry.id).in_([o.input_geometry_id for o in opts if o.input_geometry_id]),
            )
        ).all()
    } if opts else {}
    finals = {
        g.id: g.xyz_data for g in session.exec(
            select(MoleculeGeometry).where(
                col(MoleculeGeometry.id).in_([o.output_geometry_id for o in opts if o.output_geometry_id]),
            )
        ).all()
    } if opts else {}
    checks = results.connectivity_by_task(session, [o.id for o in opts])
    numbers = results.conformer_numbers(opts)
    pool = []
    for opt in opts:
        record = (
            results.for_task(session, opt, require=("ir_modes",) if ir else ())
            if opt.status == TaskStatus.successful else None
        )
        note = results.record_exclusion(record, state) if record is not None else None
        conformer = Conformer(numbers.get(opt.id), opt, degeneracy=starts.get(opt.input_geometry_id) or 1,
                              connectivity_ok=checks[opt.id]["ok"] if opt.id in checks else None, note=note,
                              xyz=finals.get(opt.output_geometry_id) if record is not None else None)
        pool.append(conformer)
        if record is None or results.excludes(note):
            continue
        if ir:
            conformer.ir_modes = results.ir_modes(record)
        correction = record["free_energy_correction"]
        sp = follow_up(session, opt, TaskType.singlepoint)
        conformer.energy_pending = sp.status in OPEN if sp is not None else opt.has_followups
        sp_record = (
            results.for_task(session, sp, require=sp_require)
            if sp is not None and sp.status == TaskStatus.successful else None
        )
        conformer.sp_record = sp_record
        if sp_record is not None:
            conformer.e_singlepoint = sp_record["energy"]
        if conformer.e_singlepoint is not None and correction is not None:
            conformer.e_combined = conformer.e_singlepoint + correction
    return pool


def split_pool(conformers: list[Conformer]) -> tuple[list[Conformer], list[Conformer]]:
    """``(pool, excluded)``: the conformers to weight, and those with an imaginary mode; failed ones in neither."""
    kept = [c for c in conformers if c.opt.status != TaskStatus.failed]
    return [c for c in kept if not results.excludes(c.note)], [c for c in kept if results.excludes(c.note)]


def weighting(conformers: list) -> str:
    """The energies the Boltzmann weights rest on: G if any conformer has it, else E_sp, never a mix."""
    if any(c.e_combined is not None for c in conformers):
        return "G"
    if any(c.e_singlepoint is not None for c in conformers):
        return "E_sp"
    return "equal"


def ensemble(
    items: list[tuple[Conformer, str, Optional[dict]]], detail: bool,
    peak: Optional[Callable[[list[tuple[Conformer, dict, float]]], Optional[dict]]] = None,
    excluded: Iterable[Conformer] = (),
) -> dict:
    """Weight the conformers whose data and energy are in; count the rest by why they are not."""
    excluded = list(excluded)
    ready = [(c, data) for c, status, data in items if status == "ok"]
    basis = weighting([c for c, _ in ready])
    have = [(c, data) for c, data in ready if basis == "equal" or _energy(c, basis) is not None]
    waiting = [c for c, _ in ready if basis != "equal" and _energy(c, basis) is None]
    # An optimisation that re-found a lower conformer is weighed once, at the lower one's degeneracy.
    twins = conformer_selection.copies(
        [c.xyz for c, _ in have], [_energy(c, basis) * HARTREE_TO_KCAL for c, _ in have],
    ) if basis != "equal" else {}
    duplicates = [(have[i][0], have[j][0]) for i, j in sorted(twins.items())]
    have = [h for i, h in enumerate(have) if i not in twins]
    weights = boltzmann_weights(
        [_energy(c, basis) for c, _ in have], degeneracies=[c.degeneracy for c, _ in have],
    )
    weighted = [(c, data, w) for (c, data), w in zip(have, weights)]
    out = {
        "count": len(have),
        "pending": sum(status == "pending" for _, status, _ in items)
                   + sum(c.energy_pending for c in waiting),
        "failed": sum(status == "failed" for _, status, _ in items),
        "unavailable": sum(status == "unavailable" for _, status, _ in items),
        "unweighted": sum(not c.energy_pending for c in waiting),
        "excluded": len(excluded),
        "duplicates": len(duplicates),
        "weighting": basis,
    }
    if excluded:
        out["excluded_conformers"] = [
            {"conformer_index": c.conformer_index, "opt_task_id": c.opt.id, "note": c.note} for c in excluded
        ]
    if detail and duplicates:
        out["duplicate_conformers"] = [
            {"conformer_index": c.conformer_index, "opt_task_id": c.opt.id, "of": kept.conformer_index}
            for c, kept in duplicates
        ]
    if peak is not None:
        out["peak"] = peak(weighted)
    if detail:
        out["conformers"] = [
            {"conformer_index": c.conformer_index, "opt_task_id": c.opt.id, "degeneracy": c.degeneracy,
             "weight": w, **({"connectivity_ok": False} if c.connectivity_ok is False else {}), **data}
            for c, data, w in weighted
        ]
    return out


def _energy(conformer, basis: str) -> Optional[float]:
    """*conformer*'s energy on the *basis* scale; None for "equal"."""
    return {"G": conformer.e_combined, "E_sp": conformer.e_singlepoint}.get(basis)


# Keyed by project name: one entry per project ever analysed, a few hundred at most.
_CACHE: dict[str, tuple[tuple, dict]] = {}


def analyze_spectra(
    project_name: str, molecule_id: Optional[int] = None, use_cache: bool = True, settings=None,
) -> dict:
    """Photophysics summaries for every flagged molecule, or the details of one.

    Only the project view is cached; a molecule's sticks are read on request.
    *settings* locate archived molecules' frozen payloads (default: the active settings).
    """
    from autodft.analysis.state_analysis import cache_signature

    if molecule_id is not None or not use_cache:
        return _analyze(project_name, molecule_id, settings=settings)
    from autodft.engine.nmr_references import REFERENCE_QUALIFIED

    # NMR shifts also depend on the reference project finishing its jobs.
    signature = (cache_signature(project_name), cache_signature(REFERENCE_QUALIFIED))
    cached = _CACHE.get(project_name)
    if cached is not None and cached[0] == signature:
        return cached[1]
    payload = _analyze(project_name, None, settings=settings)
    _CACHE[project_name] = (signature, payload)
    return payload


def pending_nmr_references(project_name: str, settings=None) -> list[str]:
    """Reference compounds a flagged NMR molecule of *project_name* still waits on.

    A frozen molecule is never re-analysed, so its reference must be in
    before it can be archived. Unflagged projects pay one cheap query.
    """
    with get_session() as session:
        flagged = session.exec(
            select(MoleculeState.id)
            .join(Molecule, col(Molecule.id) == col(MoleculeState.molecule_id))
            .where(
                Molecule.project_name == project_name,
                species(),
                MoleculeState.description == "S0",
                metadata_value("request_spec_nmr") == 1,
            )
        ).first()
    if flagged is None:
        return []
    payload = analyze_spectra(project_name, settings=settings)
    waiting = {
        ref["compound"]
        for entry in payload["molecules"]
        if not entry.get("archived") and "nmr" in entry
        for ref in entry["nmr"].get("reference", {}).values()
        if ref.get("status") == "pending"
    }
    return sorted(waiting)


def _molecule_entries(session: Session, mol: Molecule, detail: bool, nmr_references_seen: dict) -> list[dict]:
    """One entry per flagged S0 state of *mol*."""
    entries = []
    states = session.exec(
        select(MoleculeState).where(
            MoleculeState.molecule_id == mol.id,
            MoleculeState.description == "S0",
        )
    ).all()
    for state in states:
        metadata = state_metadata(state)
        wanted = categories.requested(metadata) & {
            categories.UVVIS, categories.IR, categories.NMR, categories.ESD,
        }
        nbo_wanted = categories.NBO in categories.requested(metadata)
        if not wanted and not nbo_wanted:
            continue
        needs_pool = bool(wanted & {categories.UVVIS, categories.IR, categories.NMR})
        pool, excluded = split_pool(
            conformer_pool(session, state, ir=categories.IR in wanted)
        ) if needs_pool else ([], [])
        entry: dict = {"id": mol.id, "smiles": mol.smiles, "state_id": state.id,
                       "archived": mol.archived}
        if needs_pool and not pool:
            entry["stage"] = _stage(session, state)
        if categories.UVVIS in wanted:
            items = [(c, *_uvvis(session, c)) for c in pool]
            entry["uvvis"] = ensemble(items, detail, _uvvis_peak, excluded)
            wavelengths = [t["wavelength_nm"] for _, status, data in items
                           if status == "ok" for t in data["transitions"]]
            entry["uvvis"]["shortest_nm"] = min(wavelengths) if wavelengths else None
        if categories.IR in wanted:
            # Harmonic frequencies as ORCA prints them.
            entry["ir"] = {**ensemble([(c, *_ir(c)) for c in pool], detail, _ir_peak, excluded),
                           "scaled": False, "scale_factor": 1.0}
        if categories.NMR in wanted:
            from autodft.analysis.nmr import molecule_nmr

            entry["nmr"] = molecule_nmr(session, state, pool, detail, nmr_references_seen, excluded)
        if categories.ESD in wanted:
            from autodft.analysis.esd import molecule_esd

            entry["esd"] = molecule_esd(session, state, detail)
        if nbo_wanted:
            from autodft.analysis.nbo import molecule_nbo

            entry["nbo"] = molecule_nbo(session, state, detail)
        broken = broken_geometries(session, state)
        if broken:
            entry["broken_bonds"] = broken
        entries.append(entry)
    return entries


def _analyze(project_name: str, molecule_id: Optional[int], detail: Optional[bool] = None, settings=None) -> dict:
    detail = molecule_id is not None if detail is None else detail
    molecules = []
    nmr_references_seen: dict = {}
    directory: Optional[Path] = None
    directory_resolved = False
    with get_session() as session:
        query = select(Molecule).where(Molecule.project_name == project_name, species())
        if molecule_id is not None:
            query = query.where(Molecule.id == molecule_id)
        for mol in session.exec(query.order_by(col(Molecule.id))).all():
            stored = None
            if mol.archived:
                if not directory_resolved:
                    directory = _frozen_root(project_name, settings)
                    directory_resolved = True
                stored = _read_frozen(directory, mol)
            if stored is not None:
                entries = stored["detail" if detail else "summary"]
                if stored.get("version", 1) < FROZEN_VERSION:
                    entries = _reweighed(entries, _molecule_entries(session, mol, detail, nmr_references_seen))
                molecules.extend({**entry, "archived": True} for entry in entries)
            else:
                molecules.extend(_molecule_entries(session, mol, detail, nmr_references_seen))
    return {"project": project_name, "temperature_k": ROOM_TEMPERATURE, "molecules": molecules}


def full_payload(project_name: str, settings=None) -> dict:
    """Every flagged molecule with its detail, as the photophysics export writes it, and the project's ORCA releases."""
    payload = _analyze(project_name, None, detail=True, settings=settings)
    with get_session() as session:
        releases = results.project_releases(session, project_name)
    payload["orca_releases"] = results.known_releases(r for found in releases.values() for r in found)
    return payload


def frozen_dir(project_name: str, settings) -> Path:
    """Where archiving keeps each molecule's photophysics payload."""
    return safe_subdirectory(settings.export_data_path, project_name) / "photophysics"


def _frozen_root(project_name: str, settings=None) -> Optional[Path]:
    """*project_name*'s frozen directory under *settings* (default: the active ones), or None when there isn't one."""
    root = export_dir(project_name, settings)
    directory = root / "photophysics" if root is not None else None
    return directory if directory is not None and directory.is_dir() else None


def _read_frozen(directory: Optional[Path], mol: Molecule) -> Optional[dict]:
    """*mol*'s frozen payload; None when missing, unreadable or another molecule's."""
    if directory is None:
        return None
    path = directory / f"mol_{mol.id}.json"
    try:
        stored = json.loads(path.read_text()) if path.is_file() else None
    except (OSError, ValueError):
        logger.exception("Unreadable frozen photophysics payload %s", path)
        return None
    # A wiped molecule's id can be reused by a new one.
    if stored is None or any(entry.get("smiles") != mol.smiles for entry in stored.get("summary", [])):
        return None
    return stored


def _reweighed(frozen: list[dict], fresh: list[dict]) -> list[dict]:
    """*frozen* with *fresh*'s averages where they differ only by dropped duplicates; else *frozen* (records gone)."""
    if [_totals(e) for e in fresh] != [_totals(e) for e in frozen] or not any(
            e.get("duplicates") for entry in fresh for _, e in _ensembles(entry)):
        return frozen
    return [{**old, **{k: new[k] for k in AVERAGED if k in new}} for old, new in zip(frozen, fresh)]


def _ensembles(entry: dict) -> list[tuple[str, dict]]:
    """*entry*'s averaged blocks, NBO's one per state."""
    return [(k, entry[k]) for k in ("uvvis", "ir", "nmr") if k in entry] + [
        ("nbo", s) for s in entry.get("nbo", {}).get("states", [])]


def _totals(entry: dict) -> tuple:
    """*entry*'s state and each averaged block's weighted conformers, duplicates included."""
    return entry.get("state_id"), [(k, e.get("state_id"), e["count"] + e.get("duplicates", 0))
                                   for k, e in _ensembles(entry)]


def freeze(project_name: str, settings) -> int:
    """Store the payload of every flagged molecule not archived yet; returns how many."""
    directory = frozen_dir(project_name, settings)
    nmr_references_seen: dict = {}
    written = 0
    with get_session() as session:
        molecules = session.exec(
            select(Molecule).where(
                Molecule.project_name == project_name,
                species(),
                Molecule.archived == False,  # noqa: E712
            ).order_by(col(Molecule.id))
        ).all()
        for mol in molecules:
            summary = _molecule_entries(session, mol, False, nmr_references_seen)
            if not summary:
                continue
            detail = _molecule_entries(session, mol, True, nmr_references_seen)
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"mol_{mol.id}.json"
            tmp = directory / f"mol_{mol.id}.json.tmp"
            tmp.write_text(json.dumps({"version": FROZEN_VERSION, "summary": summary, "detail": detail}))
            os.replace(tmp, path)
            written += 1
    return written


def broken_geometries(session: Session, s0: MoleculeState) -> list[dict]:
    """Successful optimisations in *s0*'s state family whose geometry lost bonds, with their conformer numbers."""
    states = session.exec(
        select(MoleculeState).where(*results.same_family(s0)).order_by(col(MoleculeState.id))
    ).all()
    opts = session.exec(
        select(ComputationTask).where(
            col(ComputationTask.state_id).in_([s.id for s in states]),
            ComputationTask.task_type == TaskType.optimization,
        ).order_by(col(ComputationTask.id))
    ).all()
    checks = results.connectivity_by_task(session, [o.id for o in opts])
    out = []
    for state in states:
        numbers = results.conformer_numbers(o for o in opts if o.state_id == state.id)
        for opt_id, index in numbers.items():
            found = checks.get(opt_id)
            if found is not None and not found["ok"]:
                out.append({"state": state.description, "state_id": state.id, "conformer_index": index,
                            "opt_task_id": opt_id, "detail": found["detail"]})
    return out


def _stage(session: Session, state: MoleculeState) -> str:
    """Why *state* has no conformer yet: ``searching`` while work is open, else ``none``."""
    tasks = session.exec(select(ComputationTask).where(ComputationTask.state_id == state.id)).all()
    busy = any(
        t.status in OPEN or (t.status == TaskStatus.successful and t.has_followups)
        for t in tasks
    )
    return "searching" if busy else "none"


def follow_up(session: Session, opt: ComputationTask, task_type: TaskType) -> Optional[ComputationTask]:
    """*opt*'s follow-up task of *task_type*, or None."""
    return session.exec(
        select(ComputationTask).where(
            ComputationTask.depends_on_task_id == opt.id,
            ComputationTask.task_type == task_type,
        )
    ).first()


def follow_up_status(
    session: Session, conformer: Conformer, task_type: TaskType,
) -> tuple[Optional[str], Optional[ComputationTask]]:
    """("pending" or "failed", None) until *conformer*'s *task_type* follow-up succeeded, then (None, task)."""
    if conformer.opt.status in OPEN:
        return "pending", None
    task = follow_up(session, conformer.opt, task_type)
    if task is None:
        # Follow-ups not created yet, or never will be.
        return ("pending" if conformer.opt.has_followups else "failed"), None
    if task.status in OPEN:
        return "pending", None
    if task.status == TaskStatus.failed:
        return "failed", None
    return None, task


def _uvvis(session: Session, conformer: Conformer) -> tuple[str, Optional[dict]]:
    status, task = follow_up_status(session, conformer, TaskType.singlepoint_uvvis)
    if status:
        return status, None
    record = results.for_task(session, task)
    transitions = results.transitions(record) if record else []
    if not transitions:
        return "unavailable", None
    return "ok", {"transitions": [
        {"root": t.root, "energy_ev": t.energy_ev, "wavelength_nm": t.wavelength_nm, "fosc": t.fosc}
        for t in transitions
    ]}


def _ir(conformer: Conformer) -> tuple[str, Optional[dict]]:
    if conformer.opt.status in OPEN:
        return "pending", None
    if not conformer.ir_modes:
        return "unavailable", None
    return "ok", {"modes": [
        {"frequency_cm": m.frequency_cm, "intensity_km_mol": m.intensity_km_mol}
        for m in conformer.ir_modes
    ]}


def _uvvis_peak(weighted: list[tuple[Conformer, dict, float]]) -> Optional[dict]:
    """The transition with the largest weight x oscillator strength."""
    best = max(
        ((w * t["fosc"], t) for _, data, w in weighted for t in data["transitions"]),
        key=lambda pair: pair[0], default=None,
    )
    if best is None:
        return None
    t = best[1]
    return {"wavelength_nm": t["wavelength_nm"], "energy_ev": t["energy_ev"], "fosc": t["fosc"]}


def _ir_peak(weighted: list[tuple[Conformer, dict, float]]) -> Optional[dict]:
    """The mode with the largest weight x intensity."""
    best = max(
        ((w * m["intensity_km_mol"], m) for _, data, w in weighted for m in data["modes"]),
        key=lambda pair: pair[0], default=None,
    )
    return dict(best[1]) if best is not None else None
