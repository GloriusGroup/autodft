"""Pick a structurally diverse subset of a conformer ensemble.

The minimum is always kept; the rest are chosen by farthest-point sampling
on symmetry-aware heavy-atom RMSD, among conformers within *window* kcal/mol
of the minimum. With a *floor*, a conformer that close to a kept one is a
copy (a methyl rotamer, say) and is skipped, so fewer than N may be kept.
Floor comparisons settle symmetric terminal groups (tBu, CF3) by permutation
instead of enumerating every automorphism, and stop at a time budget.
"""

from __future__ import annotations

import itertools
import logging
import time
from typing import Optional

import numpy as np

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
# Seconds one selection or grouping may spend comparing; past it, the answer without a floor.
BUDGET_S = 10.0
# Core automorphisms tried one by one; above this, RDKit's best core alignment alone.
MAX_CORE_MATCHES = 1000
# Symmetry matches one RDKit alignment may try; fewer can only overestimate the RMSD.
MAX_MATCHES = 10000


def diverse(xyzs: list[str], energies: list[float], n: int, window: float,
            floor: Optional[float] = None, budget: float = BUDGET_S) -> Optional[list[int]]:
    """Indices of the minimum plus the n-1 most diverse conformers within *window*, in energy order.

    None when the geometries cannot be compared.
    """
    if n < 1 or not xyzs:
        return []
    order = sorted(range(len(xyzs)), key=lambda i: energies[i])
    lowest = energies[order[0]]
    candidates = [i for i in order if energies[i] - lowest <= window]
    if floor is not None and len(candidates) > 1:
        try:
            return _diverse_distinct(xyzs, energies, candidates, n, floor, time.monotonic() + budget)
        except _OverBudget:
            logger.warning("Comparing %d conformers ran over %gs; keeping the %d lowest", len(candidates), budget, n)
            return candidates[:n]
    if len(candidates) <= n:
        return candidates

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
        picked.append(best)
        for c in range(len(candidates)):
            if c not in picked:
                nearest[c] = min(nearest[c], rdMolAlign.GetBestRMS(probe, ref, c, best))
    return [candidates[c] for c in sorted(picked)]


def _diverse_distinct(xyzs: list[str], energies: list[float], candidates: list[int], n: int, floor: float,
                      deadline: float) -> Optional[list[int]]:
    """:func:`diverse` with a floor: copies skipped, the lower of two copies kept."""
    metric = _Metric.of([xyzs[i] for i in candidates], deadline)
    if metric is None:
        # Uncomparable: as without the floor.
        return candidates if len(candidates) <= n else None
    if len(candidates) <= n:
        return [candidates[c] for c in _walk(metric, len(candidates), n, floor)]
    picked = [0]
    nearest = [metric.rms(0, c) for c in range(len(candidates))]
    while len(picked) < n:
        best = max((c for c in range(len(candidates)) if c not in picked), key=lambda c: (nearest[c], -c))
        if nearest[best] < floor:
            break
        # Of two copies, the lower stands in.
        best = next((c for c in range(best) if c not in picked and nearest[c] >= floor
                     and metric.within(c, best, floor)), best)
        picked.append(best)
        for c in range(len(candidates)):
            if c not in picked:
                nearest[c] = min(nearest[c], metric.rms(best, c))
    return [candidates[c] for c in sorted(picked)]


def distinct(xyzs: list[str], energies: list[float], n: int, floor: float,
             budget: float = BUDGET_S) -> Optional[list[int]]:
    """Indices of the n lowest conformers, skipping those within *floor* of a lower kept one, in energy order.

    None when the geometries cannot be compared or the comparison runs over *budget* seconds.
    """
    if n < 1 or not xyzs:
        return []
    order = sorted(range(len(xyzs)), key=lambda i: energies[i])
    if len(order) == 1 or n == 1:
        return order[:1]
    try:
        metric = _Metric.of([xyzs[i] for i in order], time.monotonic() + budget)
        return None if metric is None else [order[c] for c in _walk(metric, len(order), n, floor)]
    except _OverBudget:
        logger.warning("Comparing %d conformers ran over %gs; keeping the %d lowest", len(order), budget, n)
        return None


def _walk(metric: "_Metric", count: int, n: int, floor: float) -> list[int]:
    """Positions 0..count-1 in order, each kept unless within *floor* of a kept one, up to n."""
    picked = [0]
    for c in range(1, count):
        if len(picked) == n:
            break
        if not any(metric.within(p, c, floor) for p in picked):
            picked.append(c)
    return picked


def groups(xyzs: list[Optional[str]], energies: list[float], floor: float = DUPLICATE_RMSD,
           kcal: float = DUPLICATE_KCAL, budget: float = BUDGET_S) -> Optional[list[list[int]]]:
    """Groups (two or more, each in energy order) of conformers that are one: single linkage on
    within *kcal* kcal/mol and *floor* Å heavy-atom RMSD of any member.

    A geometry that is missing or unreadable joins none; only geometries of one atom list are compared.
    None when the comparison runs over *budget* seconds.
    """
    order = sorted(range(len(xyzs)), key=lambda i: energies[i])
    if not any(energies[b] - energies[a] < kcal for a, b in zip(order, order[1:])):
        return []
    by_atoms: dict[tuple, list[int]] = {}
    for i in order:
        elements = _elements(xyzs[i])
        if elements is not None:
            by_atoms.setdefault(elements, []).append(i)
    deadline = time.monotonic() + budget
    out = []
    try:
        for same in by_atoms.values():
            metric = _Metric.of([xyzs[i] for i in same], deadline) if len(same) > 1 else None
            if metric is None:
                continue
            clusters: list[list[int]] = []
            for c in range(len(same)):
                hits = [k for k, members in enumerate(clusters) if any(
                    abs(energies[same[c]] - energies[same[m]]) < kcal and metric.within(m, c, floor)
                    for m in members)]
                merged = [m for k in hits for m in clusters[k]] + [c]
                clusters = [members for k, members in enumerate(clusters) if k not in hits] + [sorted(merged)]
            out += [[same[m] for m in members] for members in clusters if len(members) > 1]
    except _OverBudget:
        logger.warning("Comparing %d conformers ran over %gs; weighing every one", len(xyzs), budget)
        return None
    return sorted(out, key=lambda members: order.index(members[0]))


class _OverBudget(Exception):
    pass


class _Metric:
    """Heavy-atom RMSD between the conformers of one mol: symmetric terminal groups (tBu methyls, CF3
    fluorines) are matched by permutation after aligning the rest, which bounds the true symmetric RMSD
    from above. Cheap bounds decide first."""

    def __init__(self, mol, deadline: float):
        from rdkit import Chem

        self.deadline = deadline
        self.coords = [np.array(c.GetPositions()) for c in mol.GetConformers()]
        self.elements = [a.GetAtomicNum() for a in mol.GetAtoms()]
        # (centre, element) -> its terminal heavy atoms of that element, where there are two or more.
        sets: dict[tuple[int, int], list[int]] = {}
        for atom in mol.GetAtoms():
            for nb in atom.GetNeighbors():
                if nb.GetDegree() == 1:
                    sets.setdefault((atom.GetIdx(), nb.GetAtomicNum()), []).append(nb.GetIdx())
        self.sets = {k: v for k, v in sets.items() if len(v) > 1}
        settled = {i for v in self.sets.values() for i in v}
        core = [i for i in range(mol.GetNumAtoms()) if i not in settled]
        self.mol, self.core, self.core_idx = mol, None, core
        if settled and len(core) >= 3:
            edit = Chem.RWMol(mol)
            for i in sorted(settled, reverse=True):
                edit.RemoveAtom(i)
            self.core = edit.GetMol()
            self.core.UpdatePropertyCache(strict=False)
            Chem.FastFindRings(self.core)
            self.matches = self.core.GetSubstructMatches(self.core, uniquify=False, maxMatches=MAX_CORE_MATCHES + 1)
        self.order = {el: [i for i, e in enumerate(self.elements) if e == el] for el in set(self.elements)}

    @classmethod
    def of(cls, xyzs: list[str], deadline: float) -> Optional["_Metric"]:
        mol = _heavy_atom_conformers(xyzs)
        return None if mol is None else cls(mol, deadline)

    def within(self, i: int, j: int, floor: float) -> bool:
        """Whether conformers *i* and *j* are within *floor*."""
        self._check()
        if self._radial_bound(i, j) >= floor:
            return False
        return _kabsch(self.coords[i], self.coords[j]) < floor or self.rms(i, j) < floor

    def rms(self, i: int, j: int) -> float:
        from rdkit.Chem import rdMolAlign

        self._check()
        if self.core is None:
            found = rdMolAlign.GetBestRMS(self.mol, self.mol, i, j, maxMatches=MAX_MATCHES)
            self._check()
            return found
        if len(self.matches) > MAX_CORE_MATCHES:
            _, _, pairs = rdMolAlign.GetBestAlignmentTransform(self.core, self.core, j, i, maxMatches=MAX_MATCHES)
            self._check()
            maps = [dict(pairs), {k: k for k in range(len(self.core_idx))}]
        else:
            maps = [dict(enumerate(m)) for m in self.matches]
        return min(self._settled(i, j, {self.core_idx[p]: self.core_idx[r] for p, r in m.items()}) for m in maps)

    def _settled(self, i: int, j: int, to_ref: dict[int, int]) -> float:
        """RMSD of *j* onto *i* with the core mapped by *to_ref* and the terminal groups paired by distance."""
        core = sorted(to_ref)
        rot, shift = _fit(self.coords[j][core], self.coords[i][[to_ref[p] for p in core]])
        probe = self.coords[j] @ rot + shift
        for (centre, element), atoms in self.sets.items():
            targets = self.sets.get((to_ref.get(centre, -1), element))
            if targets is None or len(targets) != len(atoms):
                return float("inf")
            to_ref.update(zip(atoms, (targets[k] for k in _settle(probe[atoms], self.coords[i][targets]))))
        # Realigned on the whole mapping.
        mapped = sorted(to_ref)
        return _kabsch(self.coords[j][mapped], self.coords[i][[to_ref[p] for p in mapped]])

    def _check(self) -> None:
        if time.monotonic() > self.deadline:
            raise _OverBudget

    def _radial_bound(self, i: int, j: int) -> float:
        """A lower bound of any RMSD: per element, sorted distances to the centroid compared."""
        a, b = self.coords[i], self.coords[j]
        ra, rb = np.linalg.norm(a - a.mean(0), axis=1), np.linalg.norm(b - b.mean(0), axis=1)
        total = sum(float(((np.sort(ra[idx]) - np.sort(rb[idx])) ** 2).sum()) for idx in self.order.values())
        return (total / len(self.elements)) ** 0.5


def _fit(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and shift taking *a* onto *b* (row vectors: a @ rot + shift)."""
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    rot = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
    return rot, cb - ca @ rot


def _kabsch(a: np.ndarray, b: np.ndarray) -> float:
    """RMSD of *a* onto *b* in their atom order: an upper bound of the symmetric one."""
    rot, shift = _fit(a, b)
    return float(np.sqrt(((a @ rot + shift - b) ** 2).sum(1).mean()))


def _settle(probe: np.ndarray, ref: np.ndarray) -> list[int]:
    """For each of *probe*'s atoms, its *ref* partner: the least summed squared distance (greedy past six)."""
    cost = ((probe[:, None, :] - ref[None, :, :]) ** 2).sum(2)
    k = len(probe)
    if k <= 6:
        return list(min(itertools.permutations(range(k)), key=lambda p: sum(cost[a, p[a]] for a in range(k))))
    free, out = set(range(k)), []
    for a in range(k):
        out.append(min(free, key=lambda x: cost[a, x]))
        free.discard(out[-1])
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
