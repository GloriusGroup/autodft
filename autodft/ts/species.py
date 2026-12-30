"""Species a reaction can pick, spin coupling, and the product candidates of reactants."""

from __future__ import annotations

import json
from collections import Counter
from fractions import Fraction
from typing import Iterable, NamedTuple, Optional

from sqlmodel import Session, col, select

from autodft.engine import photophysics
from autodft.extraction import connectivity, results
from autodft.models import ComputationTask, Molecule, MoleculeGeometry, MoleculeState, TaskStatus
from autodft.models.molecule import species
from autodft.models.state import state_metadata
from autodft.qm.orca import advanced, versions

# Atomic numbers g-xTB parametrises (H-Ce, Lu-Ac, U).
GXTB_Z = frozenset(list(range(1, 59)) + list(range(71, 90)) + [92])
_OPEN = (TaskStatus.created, TaskStatus.pending)
UNFINISHED = "Its work is not finished."


class Candidate(NamedTuple):
    """Products (one or two species) and the TS multiplicities that conserve spin."""

    products: tuple
    allowed: list


def spin_set(multiplicities: Iterable[int]) -> set:
    """Total spins the species couple to: {S} for one, |Sa-Sb| .. Sa+Sb for two."""
    spins = [Fraction(m - 1, 2) for m in multiplicities]
    total = {Fraction(0)}
    for s in spins:
        total = {d for t in total for d in _couple(t, s)}
    return total


def _couple(a: Fraction, b: Fraction) -> list:
    """Spins of two coupled spins *a* and *b*."""
    low, high = abs(a - b), a + b
    return [low + i for i in range(int(high - low) + 1)]


def _mult(spin: Fraction) -> int:
    return int(2 * spin) + 1


def allowed_multiplicities(react: Iterable[int], prod: Iterable[int]) -> list:
    """TS multiplicities both sides couple to, ascending (the default is the first)."""
    return sorted(_mult(s) for s in spin_set(react) & spin_set(prod))


def open_shell_singlet_warning(side: Iterable[int], multiplicity: int) -> bool:
    """Whether a singlet TS has two open-shell species on *side*."""
    side = list(side)
    return multiplicity == 1 and len(side) == 2 and all(m > 1 for m in side)


def formula(xyz: str) -> Counter:
    """Element counter of an XYZ block, H included."""
    lines = xyz.strip().splitlines()
    return Counter(line.split()[0].capitalize() for line in lines[2:2 + int(lines[0])])


def is_submultiset(part: Counter, whole: Counter) -> bool:
    """Whether every element of *part* occurs at least as often in *whole*."""
    return all(whole[k] >= n for k, n in part.items())


def _numbers(elements: Iterable) -> set:
    from rdkit import Chem

    table = Chem.GetPeriodicTable()
    return {e if isinstance(e, int) else table.GetAtomicNumber(e.capitalize()) for e in elements}


def gxtb_covers(elements: Iterable) -> bool:
    """Whether g-xTB parametrises every element (symbols or atomic numbers)."""
    return _numbers(elements) <= GXTB_Z


def has_metal(elements: Iterable) -> bool:
    """Whether any element is one the connectivity check leaves unbonded."""
    return bool(_numbers(elements) & connectivity.METALS)


def _key(entry: dict) -> tuple:
    return frozenset(entry["formula"].items()), entry["charge"]


def candidates(pool: list, reactants: list) -> list[Candidate]:
    """Singles and pairs from *pool* conserving atoms, charge and spin for *reactants*."""
    shared = {(r["family_key"], r["orca_version"]) for r in reactants}
    if len(shared) != 1:
        return []
    pool = [s for s in pool if (s["family_key"], s["orca_version"]) in shared]
    target = sum((r["formula"] for r in reactants), Counter())
    charge = sum(r["charge"] for r in reactants)
    react_ms = [r["multiplicity"] for r in reactants]
    taken = sorted(r["state_id"] for r in reactants)
    by_key: dict = {}
    for s in pool:
        by_key.setdefault(_key(s), []).append(s)

    def found(products: tuple) -> Optional[Candidate]:
        allowed = allowed_multiplicities(react_ms, [p["multiplicity"] for p in products])
        return Candidate(products, allowed) if allowed else None

    out = [c for s in by_key.get(_key({"formula": target, "charge": charge}), [])
           if s["state_id"] not in taken and (c := found((s,)))]
    position = {s["state_id"]: i for i, s in enumerate(pool)}
    for i, b in enumerate(pool):
        if not is_submultiset(b["formula"], target):
            continue
        rest = _key({"formula": target - b["formula"], "charge": charge - b["charge"]})
        for c in by_key.get(rest, []):
            if position[c["state_id"]] < i or sorted([b["state_id"], c["state_id"]]) == taken:
                continue
            if cand := found((b, c)):
                out.append(cand)
    return out


def _unfinished(session: Session, state: MoleculeState) -> bool:
    """Whether *state* has no tasks or work still open or about to get follow-ups."""
    work = session.exec(select(ComputationTask).where(ComputationTask.state_id == state.id)).all()
    return not work or any(
        t.status in _OPEN or (t.status == TaskStatus.successful and t.has_followups) for t in work
    )


def family_key(state: MoleculeState) -> tuple:
    """Headers, stored Advanced settings and ORCA version a reaction shares between species."""
    meta = state_metadata(state)
    return (results.method_family(state),
            json.dumps(advanced.stored_method_settings(meta), sort_keys=True), versions.of(meta))


def species_report(session: Session, project: str) -> tuple[list[dict], dict[int, str]]:
    """Pickable species of *project*, and a reason per state left out."""
    rows = session.exec(
        select(Molecule, MoleculeState).join(MoleculeState, col(MoleculeState.molecule_id) == Molecule.id)
        .where(Molecule.project_name == project, species())
        .order_by(col(Molecule.id), col(MoleculeState.id))
    ).all()
    entries, skipped = [], {}
    for molecule, state in rows:
        if _unfinished(session, state):
            skipped[state.id] = UNFINISHED
            continue
        pick, conformers, intact = photophysics.reported_intact(session, molecule, state)
        opt = session.get(ComputationTask, pick.opt_task_id) \
            if pick is not None and pick.e_singlepoint is not None else None
        geometry = session.get(MoleculeGeometry, opt.output_geometry_id) \
            if opt is not None and opt.output_geometry_id is not None else None
        if geometry is None:
            skipped[state.id] = ("Every conformer's optimised geometry lost bonds of the molecule."
                                 if conformers and not intact else
                                 "No conformer finished both its optimisation and its energy singlepoint.")
            continue
        entries.append({
            "state_id": state.id, "molecule_id": molecule.id, "smiles": molecule.smiles,
            "description": state.description, "charge": state.charge,
            "multiplicity": state.multiplicity, "formula": formula(geometry.xyz_data),
            "family_key": family_key(state), "orca_version": versions.of(state_metadata(state)),
            "priority": molecule.priority, "xyz": geometry.xyz_data, "geometry_id": geometry.id,
            "e_sp": pick.e_singlepoint, "g": pick.e_combined,
        })
    return entries, skipped


def species_of_project(session: Session, project: str) -> list[dict]:
    """One entry per finished, intact state of *project* with an energy singlepoint."""
    return species_report(session, project)[0]
