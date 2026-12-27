"""Per-molecule state analysis.

Computes, per molecule method family (its states at one header set) and
per conformer-selection mode:

  - Triplet energy             ΔE(T1) = E_comb(T1) − E_comb(S0)
  - T1 reorganisation energy   full 4-point Marcus on the S0↔T1 surface,
                               requires e_vert_spin_change on BOTH sides
  - Redox free energies        ox_dG  = G(ox) − G(S0)   (ΔG of S0 → ox + e⁻)
                               red_dG = G(S0) − G(red)  (−ΔG of S0 + e⁻ → red)
  - E vs SCE in MeCN           dG/F − E_abs(SCE)  (only when both states'
                               optimisations and singlepoints ran in MeCN)
  - Redox reorganisation       4-point Marcus on each S0↔ox / S0↔red surface,
                               requires the appropriate vertical SP on
                               both ends

Two conformer-selection modes:

  - ``lowest_energy``: per state, pick the conformer with the smallest
    free-energy-corrected E_combined.
  - ``rmsd_matched``: S0 keeps its lowest-energy conformer; every other
    state picks the conformer with the smallest Kabsch RMSD relative to
    the S0 reference geometry. Direct atom-by-atom RMSD is appropriate
    because every state starts from the same conformer seeds, so the
    optimised geometries preserve atom ordering.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from sqlmodel import col, func, select

from autodft.analysis import solvation
from autodft.analysis.units import HARTREE_TO_EV
from autodft.db import get_session
from autodft.extraction import results as stored
from autodft.extraction.extractor import ConformerResult, PipelineExtractor
from autodft.models import (
    ComputationHeader,
    ComputationTask,
    Molecule,
    MoleculeState,
)
from autodft.models.geometry import MoleculeGeometry
from autodft.models.result import JobResult
from autodft.qm.orca.advanced import effective_header

logger = logging.getLogger(__name__)

# Absolute SCE potential in MeCN (V). Source unverified: Pavlishchuk & Addison
# (Inorg. Chim. Acta 2000, 298, 97) give only inter-reference conversions;
# Isse & Gennaro (J. Phys. Chem. B 2010, 114, 7894) is usually cited for 4.429 V.
SCE_ABS_MECN = 4.42
SCE_SOURCE = "absolute SCE potential in MeCN, 4.42 V (source unverified; 4.429 V per Isse & Gennaro 2010)"
DG_SIGN = "ox_dG = G(ox) − G(S0); red_dG = G(S0) − G(red), i.e. −ΔG of S0 + e⁻ → red"


def detects_mecn_solvation(header_text: Optional[str]) -> bool:
    return solvation.is_mecn(header_text)


# ----------------------------------------------------------------------
# Geometry parsing + Kabsch RMSD
# ----------------------------------------------------------------------


def parse_xyz(xyz_data: str) -> tuple[list[str], np.ndarray]:
    """Parse an XYZ string into element symbols + (N, 3) coords.

    Accepts both the standard ``.xyz`` layout (count + comment + rows)
    and a bare ``symbol x y z`` table.
    """
    if not xyz_data:
        return [], np.empty((0, 3))
    lines = xyz_data.strip().splitlines()
    head = lines[0].strip().split() if lines else []
    if len(head) == 1 and head[0].isdigit():
        # Standard .xyz: count line + comment line + atom rows.
        lines = lines[2:] if len(lines) >= 2 else []
    elems: list[str] = []
    coords: list[list[float]] = []
    for ln in lines:
        parts = ln.split()
        if len(parts) < 4:
            continue
        try:
            coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
        except ValueError:
            continue
        elems.append(parts[0])
    if not coords:
        return elems, np.empty((0, 3))
    return elems, np.asarray(coords, dtype=float)


def kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    """Kabsch-aligned RMSD in Å between two (N, 3) coordinate arrays.

    Caller must ensure both arrays share atom ordering — no atom mapping
    is performed.
    """
    if p.shape != q.shape or p.size == 0:
        raise ValueError("coordinate arrays must share a non-empty shape")
    p_c = p - p.mean(axis=0)
    q_c = q - q.mean(axis=0)
    h = p_c.T @ q_c
    u, _, vt = np.linalg.svd(h)
    d = float(np.sign(np.linalg.det(vt.T @ u.T)))
    diag = np.diag([1.0, 1.0, d])
    rot = vt.T @ diag @ u.T
    rotated = p_c @ rot.T
    diff = rotated - q_c
    return float(np.sqrt((diff * diff).sum() / p.shape[0]))


# ----------------------------------------------------------------------
# Per-mode analysis
# ----------------------------------------------------------------------


@dataclass
class StatePick:
    state: str
    conformer_index: int
    opt_task_id: int
    rmsd_to_s0: Optional[float]  # Å, None for S0 and when RMSD can't be computed
    e_sp: Optional[float]                # Hartree
    e_correction: Optional[float]        # Hartree
    e_combined: Optional[float]          # Hartree
    e_vert_ox: Optional[float]           # Hartree
    e_vert_red: Optional[float]          # Hartree
    e_vert_spin_change: Optional[float]  # Hartree
    connectivity: Optional[dict] = None  # stored bond check of the optimisation (new jobs only)
    opt_mecn: bool = False               # optimisation ran in MeCN
    sp_mecn: bool = False                # singlepoint ran in MeCN


@dataclass
class ModeAnalysis:
    """Energies in Hartree (the frontend converts); redox potentials in V."""
    mode: str
    picks: dict[str, StatePick]
    # Triplet: adiabatic gap + forward / backward inner reorganisation.
    triplet_dE_adiabatic_h: Optional[float] = None
    triplet_lambda_fwd_h: Optional[float] = None
    triplet_lambda_bwd_h: Optional[float] = None
    # Oxidation: ox_dG = G(ox) − G(S0), E vs SCE, forward / backward λ.
    ox_dG_h: Optional[float] = None
    ox_E_vs_sce_v: Optional[float] = None
    ox_lambda_fwd_h: Optional[float] = None
    ox_lambda_bwd_h: Optional[float] = None
    ox_note: Optional[str] = None  # why E vs SCE is missing
    # Reduction: red_dG = G(S0) − G(red), the negative of ΔG(S0 + e⁻ → red).
    red_dG_h: Optional[float] = None
    red_E_vs_sce_v: Optional[float] = None
    red_lambda_fwd_h: Optional[float] = None
    red_lambda_bwd_h: Optional[float] = None
    red_note: Optional[str] = None


def _sce(pair: tuple[StatePick, StatePick], project_mecn: bool) -> tuple[bool, Optional[str]]:
    """Whether ΔG over *pair* gets E vs SCE, else why not; no note for an all-gas pair in an all-gas project."""
    missing = [f"{p.state} {stage}" for p in pair
               for stage, mecn in (("opt", p.opt_mecn), ("singlepoint", p.sp_mecn)) if not mecn]
    if not missing:
        return True, None
    why = "E vs SCE needs opt and singlepoint in MeCN; "
    if len(missing) == 4:
        return False, f"{why}neither {pair[0].state} nor {pair[1].state} ran in MeCN" if project_mecn else None
    listed = missing[0] if len(missing) == 1 else ", ".join(missing[:-1]) + " and " + missing[-1]
    return False, f"{why}{listed} {'is' if len(missing) == 1 else 'are'} not in MeCN"


def _compute_derived(picks: dict[str, StatePick], project_mecn: bool) -> ModeAnalysis:
    """Compute every derived quantity in Hartree (energies) and V
    (redox potentials).

    Reorganisation convention — for an electron transfer R → P:
        λ_fwd = E_P(R_geom) − E_P(P_geom)       (cost on the PRODUCT surface)
        λ_bwd = E_R(P_geom) − E_R(R_geom)       (cost on the REACTANT surface)
    The total Marcus reorg is (λ_fwd + λ_bwd) / 2 in the harmonic limit;
    here we surface both halves separately so asymmetries are visible.
    """
    ana = ModeAnalysis(mode="", picks=picks)
    s0 = picks.get("S0")
    t1 = picks.get("T1")
    ox = picks.get("ox")
    red = picks.get("red")

    # ── Triplet ───────────────────────────────────────────────────────
    if s0 and t1 and s0.e_combined is not None and t1.e_combined is not None:
        ana.triplet_dE_adiabatic_h = t1.e_combined - s0.e_combined

    # λ_T1_fwd: on T1 surface = E_vert_spin_change(S0) − E_sp(T1)
    if s0 and t1 and s0.e_vert_spin_change is not None and t1.e_sp is not None:
        ana.triplet_lambda_fwd_h = s0.e_vert_spin_change - t1.e_sp
    # λ_T1_bwd: on S0 surface = E_vert_spin_change(T1) − E_sp(S0)
    if s0 and t1 and t1.e_vert_spin_change is not None and s0.e_sp is not None:
        ana.triplet_lambda_bwd_h = t1.e_vert_spin_change - s0.e_sp

    # ── Oxidation ─────────────────────────────────────────────────────
    if s0 and ox and s0.e_combined is not None and ox.e_combined is not None:
        ana.ox_dG_h = ox.e_combined - s0.e_combined
        mecn, ana.ox_note = _sce((s0, ox), project_mecn)
        if mecn:
            ana.ox_E_vs_sce_v = ana.ox_dG_h * HARTREE_TO_EV - SCE_ABS_MECN

    # λ_ox_fwd: on ox surface = E_vert_ox(S0) − E_sp(ox)
    if s0 and ox and s0.e_vert_ox is not None and ox.e_sp is not None:
        ana.ox_lambda_fwd_h = s0.e_vert_ox - ox.e_sp
    # λ_ox_bwd: on S0 surface = E_vert_red(ox) − E_sp(S0)
    if s0 and ox and ox.e_vert_red is not None and s0.e_sp is not None:
        ana.ox_lambda_bwd_h = ox.e_vert_red - s0.e_sp

    # ── Reduction ─────────────────────────────────────────────────────
    # red_dG = G(S0) − G(red) = −ΔG_red: positive when reduction is favourable,
    # so E°_red vs SCE = red_dG/F − E_abs(SCE) with the usual sign.
    if s0 and red and s0.e_combined is not None and red.e_combined is not None:
        ana.red_dG_h = s0.e_combined - red.e_combined
        mecn, ana.red_note = _sce((s0, red), project_mecn)
        if mecn:
            ana.red_E_vs_sce_v = ana.red_dG_h * HARTREE_TO_EV - SCE_ABS_MECN

    # λ_red_fwd: on red surface = E_vert_red(S0) − E_sp(red)
    if s0 and red and s0.e_vert_red is not None and red.e_sp is not None:
        ana.red_lambda_fwd_h = s0.e_vert_red - red.e_sp
    # λ_red_bwd: on S0 surface = E_vert_ox(red) − E_sp(S0)
    if s0 and red and red.e_vert_ox is not None and s0.e_sp is not None:
        ana.red_lambda_bwd_h = red.e_vert_ox - s0.e_sp

    return ana


# ----------------------------------------------------------------------
# Archived projects: results from the frozen CSV
# ----------------------------------------------------------------------


def _parse_float(s: Optional[str]) -> Optional[float]:
    if s is None or s == "" or s == "None":
        return None
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _load_results_from_archive_csv(csv_path: Path) -> list[ConformerResult]:
    """ConformerResult rows from an archive's summary CSV (Hartree energies, opt_task_id for the geometries)."""
    results: list[ConformerResult] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                mol_id = int(row["molecule_id"])
                conf_idx = int(row["conformer_index"])
                opt_task_id = int(row["opt_task_id"])
            except (KeyError, TypeError, ValueError):
                continue
            results.append(ConformerResult(
                molecule_id=mol_id,
                smiles=row.get("smiles", ""),
                state=row.get("state", ""),
                conformer_index=conf_idx,
                opt_task_id=opt_task_id,
                e_singlepoint=_parse_float(row.get("e_singlepoint")),
                e_correction=_parse_float(row.get("e_correction")),
                e_combined=_parse_float(row.get("e_combined")),
                e_vert_spin_change=_parse_float(row.get("e_vert_spin_change")),
                e_vert_ox=_parse_float(row.get("e_vert_ox")),
                e_vert_red=_parse_float(row.get("e_vert_red")),
                note=row.get("note") or None,
            ))
    return results


def _archive_csv(project_name: str, settings) -> Optional[Path]:
    """The archive's every-conformer CSV (else ``<stem>.csv`` of older archives), or None."""
    from autodft.paths import project_file_stem, safe_subdirectory

    if settings is None:
        from autodft.api.routes import get_active_settings

        settings = get_active_settings()
    try:
        root = safe_subdirectory(settings.export_data_path, project_name)
    except ValueError:
        logger.exception("No export directory for project %r", project_name)
        return None
    stem = project_file_stem(project_name)
    for name in (f"{stem}_all_conformers.csv", f"{stem}.csv"):
        if (root / name).is_file():
            return root / name
    return None


def _is_archived(project_name: str) -> bool:
    """Whether every molecule of the project is archived."""
    with get_session() as session:
        archived_count = session.exec(
            select(func.count()).select_from(Molecule)
            .where(Molecule.project_name == project_name, Molecule.archived == True)  # noqa: E712
        ).one()
        total_count = session.exec(
            select(func.count()).select_from(Molecule).where(Molecule.project_name == project_name)
        ).one()
    return total_count > 0 and archived_count == total_count


# ----------------------------------------------------------------------
# Cache
# ----------------------------------------------------------------------

# Keyed by project name: one entry per project ever analysed, a few hundred at most.
_ANALYSIS_CACHE: dict[str, tuple[tuple, dict]] = {}


def cache_signature(project_name: str) -> tuple:
    """A cheap fingerprint of the project's tasks, stored results, molecule and state metadata, and headers."""
    def in_project(statement):
        return (
            statement.join(MoleculeState, ComputationTask.state_id == MoleculeState.id)
            .join(Molecule, MoleculeState.molecule_id == Molecule.id)
            .where(Molecule.project_name == project_name)
        )

    with get_session() as session:
        tasks = session.exec(in_project(
            select(func.count(), func.max(ComputationTask.updated_at)).select_from(ComputationTask)
        )).one()
        records = session.exec(in_project(
            select(func.count(), func.max(JobResult.updated_at)).select_from(JobResult)
            .join(ComputationTask, JobResult.task_id == ComputationTask.id)
        )).one()
        states = session.exec(
            select(
                Molecule.id, Molecule.archived, Molecule.metadata_json, MoleculeState.id,
                MoleculeState.metadata_json, MoleculeState.confsearch_header_id,
                MoleculeState.optimization_header_id, MoleculeState.singlepoint_header_id,
            )
            .outerjoin(MoleculeState, MoleculeState.molecule_id == Molecule.id)
            .where(Molecule.project_name == project_name)
            .order_by(col(Molecule.id), col(MoleculeState.id))
        ).all()
        header_ids = sorted({hid for row in states for hid in row[5:] if hid is not None})
        headers = session.exec(
            select(ComputationHeader.id, ComputationHeader.header_text)
            .where(col(ComputationHeader.id).in_(header_ids))
            .order_by(col(ComputationHeader.id))
        ).all() if header_ids else []
    inputs = hashlib.sha256(repr(([tuple(r) for r in states], [tuple(h) for h in headers])).encode()).hexdigest()
    return (*tasks, *records, inputs)


def analyze_project(
    project_name: str, use_cache: bool = True, settings=None,
    results: Optional[list[ConformerResult]] = None,
) -> dict:
    """State analysis of every molecule in a project, cached on :func:`cache_signature`.

    *settings* locate an archived project's CSV (default: the active settings);
    *results*, every conformer already extracted, spare a second extraction.
    """
    if use_cache:
        signature = cache_signature(project_name)
        cached = _ANALYSIS_CACHE.get(project_name)
        if cached is not None and cached[0] == signature:
            return cached[1]

    payload = _analyze_project_uncached(project_name, settings, results)
    if use_cache:
        _ANALYSIS_CACHE[project_name] = (signature, payload)
    return payload


# ----------------------------------------------------------------------
# Project-level driver
# ----------------------------------------------------------------------


@dataclass
class _Project:
    """What the analysis reads from the database, looked up once per project."""
    mols: list[Molecule]
    families: dict[int, list[tuple]] = field(default_factory=dict)  # molecule id -> its method families
    family_of: dict[int, tuple] = field(default_factory=dict)  # state id -> (molecule id, header ids)
    s0_of: dict[tuple, int] = field(default_factory=dict)  # family -> its S0 state id
    mecn_of: dict[int, tuple[bool, bool]] = field(default_factory=dict)  # state id -> (opt, SP) in MeCN
    opt_by_id: dict[int, ComputationTask] = field(default_factory=dict)
    geom_by_id: dict[int, MoleculeGeometry] = field(default_factory=dict)
    connectivity: dict[int, dict] = field(default_factory=dict)

    @property
    def solvation_mecn(self) -> bool:
        return any(opt and sp for opt, sp in self.mecn_of.values())


def _load_project(project_name: str, all_results: list[ConformerResult]) -> _Project:
    with get_session() as session:
        mols = session.exec(
            select(Molecule).where(Molecule.project_name == project_name).order_by(col(Molecule.id).asc())
        ).all()
        data = _Project(mols=list(mols))
        mol_ids = [m.id for m in mols if m.id is not None]
        if not mol_ids:
            return data
        states = session.exec(select(MoleculeState).where(col(MoleculeState.molecule_id).in_(mol_ids))).all()
        header_ids = {hid for st in states for hid in (st.optimization_header_id, st.singlepoint_header_id)
                      if hid is not None}
        headers = {h.id: h for h in session.exec(
            select(ComputationHeader).where(col(ComputationHeader.id).in_(list(header_ids)))
        ).all()} if header_ids else {}
        _family_index(data, states)
        for st in states:
            data.mecn_of[st.id] = _mecn(st, headers)

        opt_task_ids = [r.opt_task_id for r in all_results]
        opt_tasks = session.exec(
            select(ComputationTask).where(col(ComputationTask.id).in_(opt_task_ids))
        ).all() if opt_task_ids else []
        data.opt_by_id = {t.id: t for t in opt_tasks}
        out_geom_ids = [t.output_geometry_id for t in opt_tasks if t.output_geometry_id]
        data.geom_by_id = {g.id: g for g in session.exec(
            select(MoleculeGeometry).where(col(MoleculeGeometry.id).in_(out_geom_ids))
        ).all()} if out_geom_ids else {}
        data.connectivity = stored.connectivity_by_task(session, opt_task_ids)
    return data


def _family_index(data: _Project, states: list[MoleculeState]) -> None:
    """A method family is a molecule's states at one header set; each is analysed on its own."""
    data.family_of = {st.id: (st.molecule_id, stored.method_family(st)) for st in states}
    for st in sorted(states, key=lambda st: st.id):
        family = data.family_of[st.id]
        if family not in data.families.setdefault(st.molecule_id, []):
            data.families[st.molecule_id].append(family)
        if st.description == "S0":
            data.s0_of.setdefault(family, st.id)


def _mecn(state: MoleculeState, headers: dict) -> tuple[bool, bool]:
    """(opt, SP) in MeCN, each header read as rendered with the state's Advanced settings."""
    metadata = json.loads(state.metadata_json) if state.metadata_json else {}
    return tuple(
        hid in headers and detects_mecn_solvation(effective_header(headers[hid].header_text, metadata, stage))
        for hid, stage in ((state.optimization_header_id, "optimization"),
                           (state.singlepoint_header_id, "singlepoint"))
    )


def _group(all_results: list[ConformerResult], data: _Project) -> tuple[dict, dict]:
    """``(groups, excluded)``: family -> state -> results, placed by their task's state; kept ones by opt_task_id."""
    groups: dict[tuple, dict[str, list[ConformerResult]]] = {}
    excluded: dict[tuple, dict[str, list[ConformerResult]]] = {}
    for r in all_results:
        task = data.opt_by_id.get(r.opt_task_id)
        if task is None:
            continue
        target = excluded if stored.excludes(r.note) else groups
        target.setdefault(data.family_of[task.state_id], {}).setdefault(r.state, []).append(r)
    for per_state in groups.values():
        for rs in per_state.values():
            rs.sort(key=lambda r: r.opt_task_id)
    return groups, excluded


def _coords_for(data: _Project, opt_task_id: int) -> Optional[np.ndarray]:
    task = data.opt_by_id.get(opt_task_id)
    g = data.geom_by_id.get(task.output_geometry_id) if task and task.output_geometry_id else None
    if not g:
        return None
    _, coords = parse_xyz(g.xyz_data)
    return coords if coords.size else None


def _rmsd_against(data: _Project, opt_task_id: int, ref: Optional[np.ndarray]) -> Optional[float]:
    if ref is None or ref.size == 0:
        return None
    coords = _coords_for(data, opt_task_id)
    if coords is None or coords.shape != ref.shape:
        return None
    try:
        return kabsch_rmsd(coords, ref)
    except Exception:
        return None


def _pick_from(data: _Project, state: str, r: ConformerResult, ref: Optional[np.ndarray]) -> StatePick:
    opt_mecn, sp_mecn = data.mecn_of.get(data.opt_by_id[r.opt_task_id].state_id, (False, False))
    return StatePick(
        state=state,
        conformer_index=r.conformer_index,
        opt_task_id=r.opt_task_id,
        rmsd_to_s0=(_rmsd_against(data, r.opt_task_id, ref) if state != "S0" else None),
        e_sp=r.e_singlepoint,
        e_correction=r.e_correction,
        e_combined=r.e_combined,
        e_vert_ox=r.e_vert_ox,
        e_vert_red=r.e_vert_red,
        e_vert_spin_change=r.e_vert_spin_change,
        connectivity=data.connectivity.get(r.opt_task_id),
        opt_mecn=opt_mecn,
        sp_mecn=sp_mecn,
    )


def _lowest(pool: list[ConformerResult]) -> Optional[ConformerResult]:
    return min((r for r in pool if r.e_combined is not None), key=lambda r: r.e_combined, default=None)


def _picks_lowest(data: _Project, per_state: dict, ref: Optional[np.ndarray]) -> dict[str, StatePick]:
    """Mode 1: the lowest-energy conformer per state."""
    return {st: _pick_from(data, st, cand, ref) for st, pool in per_state.items()
            if (cand := _lowest(pool)) is not None}


def _picks_rmsd(data: _Project, per_state: dict, picks_low: dict[str, StatePick],
                ref: Optional[np.ndarray]) -> dict[str, StatePick]:
    """Mode 2: S0 keeps its lowest; every other state its conformer closest to it, else its lowest."""
    picks: dict[str, StatePick] = {"S0": picks_low["S0"]} if "S0" in picks_low else {}
    for st, pool in per_state.items():
        if st == "S0":
            continue
        scored = [(rmsd, r) for r in pool if r.e_combined is not None
                  and (rmsd := _rmsd_against(data, r.opt_task_id, ref)) is not None]
        if scored:
            picks[st] = _pick_from(data, st, min(scored, key=lambda x: x[0])[1], ref)
        elif st in picks_low:
            # No RMSD (e.g. a missing geometry): the lowest pick, its rmsd_to_s0 None.
            picks[st] = picks_low[st]
    return picks


def _molecule_entry(data: _Project, m: Molecule, family: tuple, groups: dict, excluded: dict) -> dict:
    """One method family's row: both modes, or why it was skipped."""
    per_state = groups.get(family, {})
    left_out = {
        st: {"count": len(rs), "conformers": [
            {"conformer_index": r.conformer_index, "opt_task_id": r.opt_task_id, "note": r.note}
            for r in sorted(rs, key=lambda r: r.opt_task_id)
        ]}
        for st, rs in excluded.get(family, {}).items()
    }
    extra = {"state_id": data.s0_of.get(family), "header_ids": list(family[1])}
    if left_out:
        extra["excluded"] = left_out
    row = {"id": m.id, "smiles": m.smiles}

    if "S0" not in per_state:
        note = ("Every S0 conformer has an imaginary mode below its cutoff; analysis skipped."
                if "S0" in left_out else "No S0 conformers extracted yet — analysis skipped.")
        return {**row, "modes": None, "note": note, **extra}
    s0_lowest = _lowest(per_state["S0"])
    if s0_lowest is None:
        return {**row, "modes": None,
                "note": "S0 has no conformer with both SP energy and free-energy correction.", **extra}

    ref = _coords_for(data, s0_lowest.opt_task_id)
    picks_low = _picks_lowest(data, per_state, ref)
    modes = {}
    for mode, picks in (("lowest_energy", picks_low), ("rmsd_matched", _picks_rmsd(data, per_state, picks_low, ref))):
        ana = _compute_derived(picks, data.solvation_mecn)
        ana.mode = mode
        modes[mode] = _ana_to_dict(ana)
    return {**row, "modes": modes, **extra}


def _analyze_project_uncached(project_name: str, settings=None,
                              results: Optional[list[ConformerResult]] = None) -> dict:
    """Live projects from their stored results; an archived one from its archive CSV (geometries stay in the DB)."""
    is_archived = _is_archived(project_name)
    all_results: list[ConformerResult] = []
    archive_source: Optional[str] = None
    if is_archived:
        csv_path = _archive_csv(project_name, settings)
        if csv_path is not None:
            all_results = _load_results_from_archive_csv(csv_path)
            archive_source = str(csv_path)
    if not all_results:
        all_results = results if results is not None else \
            PipelineExtractor(project_name).extract_results(all_conformers=True)

    data = _load_project(project_name, all_results)
    groups, excluded = _group(all_results, data)
    molecules = [
        _molecule_entry(data, m, family, groups, excluded)
        for m in data.mols for family in data.families.get(m.id) or [(m.id, (None, None, None))]
    ]
    return {
        "project": project_name,
        "solvation_mecn": data.solvation_mecn,
        "sce_ref": SCE_ABS_MECN,
        "archived": is_archived,
        "archive_source": archive_source,
        "molecules": molecules,
    }


def _ana_to_dict(a: ModeAnalysis) -> dict:
    out = {
        "mode": a.mode,
        "picks": {
            st: _pick_to_dict(p)
            for st, p in a.picks.items()
        },
        "triplet": {
            "dE_adiabatic_h": a.triplet_dE_adiabatic_h,
            "lambda_fwd_h":   a.triplet_lambda_fwd_h,
            "lambda_bwd_h":   a.triplet_lambda_bwd_h,
        },
        "ox": {
            "dG_h":          a.ox_dG_h,
            "E_vs_sce_v":    a.ox_E_vs_sce_v,
            "lambda_fwd_h":  a.ox_lambda_fwd_h,
            "lambda_bwd_h":  a.ox_lambda_bwd_h,
        },
        "red": {
            "dG_h":          a.red_dG_h,
            "E_vs_sce_v":    a.red_E_vs_sce_v,
            "lambda_fwd_h":  a.red_lambda_fwd_h,
            "lambda_bwd_h":  a.red_lambda_bwd_h,
        },
    }
    # Only a withheld potential has one.
    for key, note in (("ox", a.ox_note), ("red", a.red_note)):
        if note:
            out[key]["note"] = note
    return out


def _pick_to_dict(p: StatePick) -> dict:
    out = {
        "state": p.state,
        "conformer_index": p.conformer_index,
        "opt_task_id": p.opt_task_id,
        "rmsd_to_s0": p.rmsd_to_s0,
        "e_sp": p.e_sp,
        "e_correction": p.e_correction,
        "e_combined": p.e_combined,
        "e_vert_ox": p.e_vert_ox,
        "e_vert_red": p.e_vert_red,
        "e_vert_spin_change": p.e_vert_spin_change,
    }
    # Only jobs judged since the check existed have one; older payloads stay as they were.
    if p.connectivity is not None:
        out["connectivity"] = p.connectivity
    return out


# ----------------------------------------------------------------------
# XLSX export
# ----------------------------------------------------------------------

# Per-mode sheet columns: (header, key path, width).
_MODE_COLUMNS = (
    ("mol_id",                "id",                        8),
    ("smiles",                "smiles",                    30),
    # Conformer picks per state (index + RMSD vs S0 in Å)
    ("S0_conf",               "picks.S0.conformer_index",  8),
    ("T1_conf",               "picks.T1.conformer_index",  8),
    ("T1_rmsd_to_S0_A",       "picks.T1.rmsd_to_s0",       14),
    ("ox_conf",               "picks.ox.conformer_index",  8),
    ("ox_rmsd_to_S0_A",       "picks.ox.rmsd_to_s0",       14),
    ("red_conf",              "picks.red.conformer_index", 8),
    ("red_rmsd_to_S0_A",      "picks.red.rmsd_to_s0",      14),
    # Triplet (Hartree)
    ("triplet_dE_adiab_Eh",   "triplet.dE_adiabatic_h",    22),
    ("triplet_lambda_fwd_Eh", "triplet.lambda_fwd_h",      22),
    ("triplet_lambda_bwd_Eh", "triplet.lambda_bwd_h",      22),
    # Oxidation: G(ox) − G(S0)
    ("ox_dG_Eh",              "ox.dG_h",                   22),
    ("ox_E_vs_SCE_V",         "ox.E_vs_sce_v",             22),
    ("ox_lambda_fwd_Eh",      "ox.lambda_fwd_h",           22),
    ("ox_lambda_bwd_Eh",      "ox.lambda_bwd_h",           22),
    # Reduction: G(S0) − G(red)
    ("red_dG_Eh",             "red.dG_h",                  22),
    ("red_E_vs_SCE_V",        "red.E_vs_sce_v",            22),
    ("red_lambda_fwd_Eh",     "red.lambda_fwd_h",          22),
    ("red_lambda_bwd_Eh",     "red.lambda_bwd_h",          22),
)
# Conformers sheet columns: (header, pick key, width).
_CONFORMER_COLUMNS = (
    ("rmsd_to_S0_A",          "rmsd_to_s0",         14),
    ("e_sp_Eh",               "e_sp",               18),
    ("e_correction_Eh",       "e_correction",       18),
    ("e_combined_Eh",         "e_combined",         18),
    ("e_vert_ox_Eh",          "e_vert_ox",          18),
    ("e_vert_red_Eh",         "e_vert_red",         18),
    ("e_vert_spin_change_Eh", "e_vert_spin_change", 22),
)
_CONFORMER_KEYS = (("mode", 16), ("mol_id", 8), ("smiles", 30), ("state", 8), ("conformer_index", 8),
                   ("opt_task_id", 10))
_MODES = (("lowest_energy", "Lowest Energy"), ("rmsd_matched", "RMSD Matched"))
_SCE_NOTE_COLUMNS = ["ox_sce_note", "red_sce_note"]
_FAMILY_COLUMNS = ["S0_state_id", "confsearch_header_id", "optimization_header_id", "singlepoint_header_id"]


def _lookup(obj: object, path: str):
    cur = obj
    for part in path.split("."):
        if cur is None:
            return None
        if isinstance(cur, dict):
            cur = cur.get(part)
        else:
            cur = getattr(cur, part, None)
    return cur


def _check_text(found: Optional[dict]) -> Optional[str]:
    """``ok``, what broke, or None when the optimisation was never checked."""
    if found is None:
        return None
    return "ok" if found["ok"] else found["detail"]


def _broken_bonds(ana: Optional[dict]) -> Optional[str]:
    """Each pick's bond check, e.g. ``S0: ok | T1: dissociated: ... | red: unchecked``; None if none has one."""
    picks = (ana or {}).get("picks") or {}
    if not any("connectivity" in p for p in picks.values()):
        return None
    return " | ".join(
        f"{st}: {_check_text(p.get('connectivity')) or 'unchecked'}" for st, p in picks.items()
    )


def _family_cells(m: dict) -> list:
    """An analysis row's family: its S0 state id and header ids."""
    return [m.get("state_id"), *(m.get("header_ids") or [None] * 3)]


def _write_rows(ws, header: list[str], rows: list[list], widths: list[int]) -> None:
    """A styled header row, then *rows*; *widths* for the first columns."""
    from openpyxl.styles import Alignment

    from autodft.analysis.photophysics_export import HEADER_FILL, HEADER_FONT

    ws.append(header)
    for cell in ws[1]:
        cell.font, cell.fill, cell.alignment = HEADER_FONT, HEADER_FILL, Alignment(horizontal="center")
    for row in rows:
        ws.append(row)
    for col_idx, width in enumerate(widths, start=1):
        ws.column_dimensions[ws.cell(row=1, column=col_idx).column_letter].width = width


def _summary_sheet(ws, payload: dict) -> None:
    from openpyxl.styles import Font

    ids = [m.get("id") for m in payload.get("molecules", [])]
    rows = (
        ("Project", payload.get("project")),
        ("Archived", "yes" if payload.get("archived") else "no"),
        ("MeCN solvation", "detected" if payload.get("solvation_mecn") else "not detected"),
        ("SCE reference (V)", payload.get("sce_ref")),
        ("SCE convention", SCE_SOURCE),
        ("Source", payload.get("archive_source") or "live ORCA outputs"),
        ("Molecules", len(set(ids))),
        ("Redox ΔG sign", DG_SIGN),
    )
    for row in rows:
        ws.append(row)
    for row in range(1, len(rows) + 1):
        ws.cell(row=row, column=1).font = Font(bold=True)
    ws.column_dimensions["A"].width = 26
    ws.column_dimensions["B"].width = 60


def build_xlsx_bytes(payload: dict) -> bytes:
    """The :func:`analyze_project` payload as XLSX: Summary, a sheet per mode, and every pick's energies."""
    from io import BytesIO

    from openpyxl import Workbook

    wb = Workbook()
    summary = wb.active
    summary.title = "Summary"
    _summary_sheet(summary, payload)

    molecules = payload.get("molecules", [])
    analyses = [ana for m in molecules for ana in (m.get("modes") or {}).values() if ana]
    # Bond checks exist only for jobs judged since they were added; without any, the old layout.
    checked = any("connectivity" in p for ana in analyses for p in (ana.get("picks") or {}).values())
    # A molecule with several method families gets one row each, named by the last columns.
    families = len({m.get("id") for m in molecules}) < len(molecules)
    # Why a potential was withheld, only when some molecule has a reason.
    notes = any("note" in (ana.get(key) or {}) for ana in analyses for key in ("ox", "red"))

    tail = ((["broken_bonds"] if checked else []) + (_SCE_NOTE_COLUMNS if notes else [])
            + (_FAMILY_COLUMNS if families else []))
    for mode_key, sheet_title in _MODES:
        rows = []
        for m in molecules:
            ana = (m.get("modes") or {}).get(mode_key)
            row = [m.get("id"), m.get("smiles"), *(_lookup(ana, path) for _, path, _ in _MODE_COLUMNS[2:])]
            rows.append(row + ([_broken_bonds(ana)] if checked else [])
                        + ([_lookup(ana, f"{key}.note") for key in ("ox", "red")] if notes else [])
                        + (_family_cells(m) if families else []))
        _write_rows(wb.create_sheet(sheet_title), [c[0] for c in _MODE_COLUMNS] + tail, rows,
                    [c[2] for c in _MODE_COLUMNS])

    rows = []
    for m in molecules:
        for mode_key, _ in _MODES:
            ana = (m.get("modes") or {}).get(mode_key)
            for st, p in ((ana or {}).get("picks") or {}).items():
                rows.append([mode_key, m.get("id"), m.get("smiles"), st, p.get("conformer_index"),
                             p.get("opt_task_id"), *(p.get(key) for _, key, _ in _CONFORMER_COLUMNS)]
                            + ([_check_text(p.get("connectivity"))] if checked else [])
                            + (_family_cells(m) if families else []))
    header = [k for k, _ in _CONFORMER_KEYS] + [c[0] for c in _CONFORMER_COLUMNS] \
        + (["connectivity"] if checked else []) + (_FAMILY_COLUMNS if families else [])
    _write_rows(wb.create_sheet("Conformers"), header, rows,
                [w for _, w in _CONFORMER_KEYS] + [c[2] for c in _CONFORMER_COLUMNS])

    out = BytesIO()
    wb.save(out)
    return out.getvalue()
