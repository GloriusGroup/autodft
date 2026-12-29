"""Pick a structurally diverse subset of a conformer ensemble.

The minimum is always kept; the rest are chosen by farthest-point sampling
on symmetry-aware heavy-atom RMSD, among conformers within *window* kcal/mol
of the minimum. With a *floor*, a conformer that close to a kept one is a
copy (a methyl rotamer, say) and is skipped, so fewer than N may be kept.
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

# The metadata key holding the window in kcal/mol; absent means keep the N lowest.
DIVERSITY_WINDOW = "conformer_diversity_window"
# Conformers a state keeps without a max_conformers_<state> of its own.
MAX_CONFORMERS_DEFAULT = 1
# The metadata key holding the floor in Å, written at submission; absent means copies are kept.
DEDUP_RMSD = "conformer_dedup_rmsd"
# Å heavy-atom RMSD below which two conformers are one.
DUPLICATE_RMSD = 0.1
# kcal/mol: optimised conformers this close in energy (and within DUPLICATE_RMSD) are one.
DUPLICATE_KCAL = 0.1


def diverse(xyzs: list[str], energies: list[float], n: int, window: float,
            floor: Optional[float] = None) -> Optional[list[int]]:
    """Indices of the minimum plus the n-1 most diverse conformers within *window*, in energy order.

    None when the geometries cannot be compared.
    """
    if n < 1 or not xyzs:
        return []
    order = sorted(range(len(xyzs)), key=lambda i: energies[i])
    lowest = energies[order[0]]
    candidates = [i for i in order if energies[i] - lowest <= window]
    if len(candidates) <= n:
        if floor is None:
            return candidates
        kept = distinct([xyzs[i] for i in candidates], [energies[i] for i in candidates], n, floor)
        # Uncomparable: all of them, as without the floor.
        return candidates if kept is None else [candidates[c] for c in kept]

    mol = _heavy_atom_conformers([xyzs[i] for i in candidates])
    if mol is None:
        return None

    from rdkit import Chem
    from rdkit.Chem import rdMolAlign

    ref, probe = Chem.Mol(mol), Chem.Mol(mol)
    picked = [0]
    nearest = [rdMolAlign.GetBestRMS(probe, ref, c, 0) for c in range(len(candidates))]
    while len(picked) < n:
        # Ties go to the lower energy (candidates are in energy order).
        best = max((c for c in range(len(candidates)) if c not in picked), key=lambda c: (nearest[c], -c))
        if floor is not None and nearest[best] < floor:
            break
        if floor is not None:
            # Of two copies, the lower stands in.
            best = next((c for c in range(best) if c not in picked and nearest[c] >= floor
                         and rdMolAlign.GetBestRMS(probe, ref, c, best) < floor), best)
        picked.append(best)
        for c in range(len(candidates)):
            if c not in picked:
                nearest[c] = min(nearest[c], rdMolAlign.GetBestRMS(probe, ref, c, best))
    return [candidates[c] for c in sorted(picked)]


def distinct(xyzs: list[str], energies: list[float], n: int, floor: float) -> Optional[list[int]]:
    """Indices of the n lowest conformers, skipping those within *floor* of a lower kept one, in energy order.

    None when the geometries cannot be compared.
    """
    if n < 1 or not xyzs:
        return []
    order = sorted(range(len(xyzs)), key=lambda i: energies[i])
    if len(order) == 1 or n == 1:
        return order[:1]
    mol = _heavy_atom_conformers([xyzs[i] for i in order])
    if mol is None:
        return None

    from rdkit import Chem
    from rdkit.Chem import rdMolAlign

    ref, probe = Chem.Mol(mol), Chem.Mol(mol)
    picked = [0]
    for c in range(1, len(order)):
        if len(picked) == n:
            break
        if all(rdMolAlign.GetBestRMS(probe, ref, p, c) >= floor for p in picked):
            picked.append(c)
    return [order[c] for c in picked]


def copies(xyzs: list[Optional[str]], energies: list[float],
           floor: float = DUPLICATE_RMSD, kcal: float = DUPLICATE_KCAL) -> dict[int, int]:
    """``{index: the lower kept index it repeats}``: within *kcal* kcal/mol and *floor* Å heavy-atom RMSD.

    A geometry that is missing or unreadable repeats none; only geometries of one atom list are compared.
    """
    order = sorted(range(len(xyzs)), key=lambda i: energies[i])
    if not any(energies[b] - energies[a] < kcal for a, b in zip(order, order[1:])):
        return {}
    groups: dict[tuple, list[int]] = {}
    for i in order:
        elements = _elements(xyzs[i])
        if elements is not None:
            groups.setdefault(elements, []).append(i)

    from rdkit import Chem
    from rdkit.Chem import rdMolAlign

    out = {}
    for same in groups.values():
        mol = _heavy_atom_conformers([xyzs[i] for i in same]) if len(same) > 1 else None
        if mol is None:
            continue
        ref, probe = Chem.Mol(mol), Chem.Mol(mol)
        kept: list[int] = []
        for c, i in enumerate(same):
            twin = next((k for k in kept if abs(energies[i] - energies[same[k]]) < kcal
                         and rdMolAlign.GetBestRMS(probe, ref, k, c) < floor), None)
            if twin is None:
                kept.append(c)
            else:
                out[i] = same[twin]
    return out


def _elements(xyz: Optional[str]) -> Optional[tuple]:
    """*xyz*'s atomic numbers; None if it does not read."""
    from rdkit import Chem, rdBase

    if not xyz:
        return None
    quiet = rdBase.BlockLogs()  # noqa: F841 - logs stay blocked while it lives
    try:
        mol = Chem.MolFromXYZBlock(xyz)
    except Exception:  # noqa: BLE001 - an unreadable geometry is no one's copy
        return None
    return tuple(a.GetAtomicNum() for a in mol.GetAtoms()) if mol is not None and mol.GetNumAtoms() else None


def _heavy_atom_conformers(xyzs: list[str]):
    """One heavy-atom mol with every xyz as a conformer; None if they don't share one atom list."""
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdDetermineBonds

    quiet = rdBase.BlockLogs()  # noqa: F841 - logs stay blocked while it lives
    try:
        mol = Chem.MolFromXYZBlock(xyzs[0])
        rdDetermineBonds.DetermineConnectivity(mol)
        elements = [a.GetAtomicNum() for a in mol.GetAtoms()]
        mol.RemoveAllConformers()
        for xyz in xyzs:
            other = Chem.MolFromXYZBlock(xyz)
            if other is None or [a.GetAtomicNum() for a in other.GetAtoms()] != elements:
                return None
            mol.AddConformer(Chem.Conformer(other.GetConformer()), assignId=True)
        heavy = Chem.RemoveHs(mol, sanitize=False)
        Chem.FastFindRings(heavy)
        return heavy
    except Exception:  # noqa: BLE001 - an unreadable ensemble falls back to the N lowest
        logger.exception("Could not compare conformers")
        return None
