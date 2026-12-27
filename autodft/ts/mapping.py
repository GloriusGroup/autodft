"""Atom mapping of a reaction: reactant atom index -> product atom index, and the bonds that change."""

from __future__ import annotations

import itertools
import logging
import math
import time
from collections import Counter
from typing import Iterable, Iterator, NamedTuple, Optional

import numpy as np

from autodft.extraction import connectivity
from autodft.ts import species

MAX_BONDS = 3
MAX_CANDIDATE_SETS = 200_000
MAX_MATCHES = 1000
TIME_LIMIT_S = 10
_ASK = "give a mapped SMILES"

logger = logging.getLogger(__name__)


class MappingError(ValueError):
    """A reaction that cannot be mapped, with the reason."""


class MappingResult(NamedTuple):
    mapping: list  # reactant index -> product index
    formed: list  # (i, j) reactant indices, i < j
    broken: list
    n_matches: int
    n_rearrangements: int
    truncated: bool = False  # some isomorphisms past MAX_MATCHES were not scored


class Side(NamedTuple):
    """One side of a reaction: its species combined, in input order."""

    graph: object  # RDKit Mol of elements and single bonds
    xyz: np.ndarray
    fragment: list  # species index per atom


def side(xyzs: Iterable[str]) -> Side:
    """Connectivity graph, coordinates and species of each atom of *xyzs*."""
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdDetermineBonds

    quiet = rdBase.BlockLogs()  # noqa: F841 - logs stay blocked while it lives
    graph, coords, fragment = None, [], []
    for k, xyz in enumerate(xyzs):
        mol = Chem.MolFromXYZBlock(xyz)
        if mol is None:
            raise MappingError(f"species {k + 1}: unreadable geometry")
        rdDetermineBonds.DetermineConnectivity(mol)
        coords.append(mol.GetConformer().GetPositions())
        fragment += [k] * mol.GetNumAtoms()
        mol = connectivity._graph(mol)
        graph = mol if graph is None else Chem.CombineMols(graph, mol)
    return Side(graph, np.vstack(coords), fragment)


def _z(mol) -> list:
    return [a.GetAtomicNum() for a in mol.GetAtoms()]


def _edges(mol) -> set:
    return {_bond(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()}


def _bond(i: int, j: int) -> tuple:
    return (i, j) if i < j else (j, i)


def _pair(z: list, e: tuple) -> tuple:
    return tuple(sorted((z[e[0]], z[e[1]])))


def _graph_mol(z: list, edges: Iterable):
    from rdkit import Chem

    rw = Chem.RWMol()
    for n in z:
        atom = Chem.Atom(n)
        atom.SetNoImplicit(True)
        rw.AddAtom(atom)
    for i, j in edges:
        rw.AddBond(i, j, Chem.BondType.SINGLE)
    mol = rw.GetMol()
    mol.UpdatePropertyCache(strict=False)
    return mol


def kabsch(p: np.ndarray, q: np.ndarray) -> tuple:
    """Rotation r and centroids so that (p - pc) @ r.T + qc best fits q."""
    pc, qc = p.mean(0), q.mean(0)
    u, _, vt = np.linalg.svd((p - pc).T @ (q - qc))
    d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    return vt.T @ np.diag([1, 1, d]) @ u.T, pc, qc


def rmsd_aligned(p: np.ndarray, q: np.ndarray) -> float:
    """RMSD of *p* onto *q* after the best rigid fit."""
    r, pc, qc = kabsch(p, q)
    return float(np.sqrt((((p - pc) @ r.T + qc - q) ** 2).sum(1).mean()))


def _limit(nf: int, nb: int) -> None:
    if nf > MAX_BONDS or nb > MAX_BONDS:
        raise MappingError(f"{nf} formed / {nb} broken bonds: more than {MAX_BONDS}")


def _signatures(z: list, adj, atoms: Iterable) -> Counter:
    """Element and neighbour elements of each of *atoms*, an isomorphism invariant."""
    return Counter((z[i], tuple(sorted(z[j] for j in adj[i]))) for i in atoms)


def bond_changes(reactant: Side, product: Side) -> tuple:
    """Bonds per element pair the reactant must form and break at least."""
    zr, zp = _z(reactant.graph), _z(product.graph)
    before = Counter(_pair(zr, e) for e in _edges(reactant.graph))
    after = Counter(_pair(zp, e) for e in _edges(product.graph))
    return after - before, before - after


def rearrangements(reactant: Side, product: Side, deadline: float, exchange: int = 0) -> Iterator[tuple]:
    """(formed, broken) bond sets that close the element-pair gap to *product*.

    *exchange* more bonds of an element pair break and re-form (an H moving from C to C).
    """
    zr, er = _z(reactant.graph), _edges(reactant.graph)
    zp = _z(product.graph)
    min_form, min_break = bond_changes(reactant, product)
    nf, nb = sum(min_form.values()) + exchange, sum(min_break.values()) + exchange
    _limit(nf, nb)
    types = sorted({_pair(zr, e) for e in er})
    needs = []
    for swap in itertools.combinations_with_replacement(types, exchange):
        needs.append((min_form + Counter(swap), min_break + Counter(swap)))

    deg_r = [reactant.graph.GetAtomWithIdx(i).GetDegree() for i in range(len(zr))]
    deg_p: dict = {}
    for atom in product.graph.GetAtoms():
        deg_p.setdefault(atom.GetAtomicNum(), []).append(atom.GetDegree())
    form_types = set().union(*(f for f, _ in needs))
    break_types = set().union(*(b for _, b in needs))
    form = [(i, j) for i, j in itertools.combinations(range(len(zr)), 2)
            if (i, j) not in er and _pair(zr, (i, j)) in form_types]
    brk = [e for e in er if _pair(zr, e) in break_types]
    # An atom gains a bond only if some product atom of its element can have that degree, net of
    # what it may lose; likewise for losing one. Two passes settle the mutual dependence.
    for _ in range(2):
        lose = Counter(i for e in brk for i in e)
        gain = Counter(i for e in form for i in e)
        form = [e for e in form
                if all(max(deg_p[zr[i]]) >= deg_r[i] + 1 - min(lose[i], nb) for i in e)]
        brk = [e for e in brk
               if all(min(deg_p[zr[i]]) <= deg_r[i] - 1 + min(gain[i], nf) for i in e)]

    def groups(cands: list, need: Counter) -> list:
        by = {t: [e for e in cands if _pair(zr, e) == t] for t in need}
        return [list(itertools.combinations(by[t], k)) for t, k in sorted(need.items())]

    plans = [groups(form, f) + groups(brk, b) for f, b in needs]
    total = sum(math.prod(len(g) for g in plan) for plan in plans)
    if total > MAX_CANDIDATE_SETS:
        raise MappingError(f"ambiguous: {total} candidate bond sets (more than {MAX_CANDIDATE_SETS}); {_ASK}")

    adj = [set() for _ in zr]
    for i, j in er:
        adj[i].add(j)
        adj[j].add(i)
    target = _signatures(zp, [[n.GetIdx() for n in a.GetNeighbors()] for a in product.graph.GetAtoms()],
                         range(len(zp)))
    base = _signatures(zr, adj, range(len(zr)))
    for (f, _), plan in zip(needs, plans):
        for parts in itertools.product(*plan):
            if time.perf_counter() > deadline:
                raise MappingError(f"ambiguous: no answer within {TIME_LIMIT_S} s; {_ASK}")
            formed = [e for part in parts[:len(f)] for e in part]
            broken = [e for part in parts[len(f):] for e in part]
            if _fits(zr, adj, base, target, formed, broken):
                yield formed, broken


def _fits(z: list, adj: list, base: Counter, target: Counter, formed: list, broken: list) -> bool:
    """Whether the edited graph has the product's atom signatures."""
    touched = {i for e in formed + broken for i in e}
    new = {i: set(adj[i]) for i in touched}
    for i, j in formed:
        new[i].add(j)
        new[j].add(i)
    for i, j in broken:
        new[i].discard(j)
        new[j].discard(i)
    sig = base.copy()
    sig.subtract(_signatures(z, adj, touched))
    sig.update(_signatures(z, new, touched))
    return +sig == target


def _score(reactant: Side, product: Side, m: list) -> float:
    """Kabsch RMSD summed over the atom groups shared by one reactant and one product species."""
    parts: dict = {}
    for r, p in enumerate(m):
        parts.setdefault((reactant.fragment[r], product.fragment[p]), []).append(r)
    return sum(rmsd_aligned(reactant.xyz[rs], product.xyz[[m[r] for r in rs]]) for rs in parts.values())


def _best(reactant: Side, product: Side, candidates: Iterable[tuple], deadline: float,
          too_slow: str) -> Optional[MappingResult]:
    """The isomorphism of lowest RMSD over every rearrangement in *candidates*."""
    zr, er = _z(reactant.graph), _edges(reactant.graph)
    best, n_matches, n_rearr, truncated = None, 0, 0, False
    for formed, broken in candidates:
        edited = _graph_mol(zr, (er | set(formed)) - set(broken))
        matches = edited.GetSubstructMatches(product.graph, uniquify=False, maxMatches=MAX_MATCHES)
        if not matches:
            continue
        n_rearr += 1
        truncated |= len(matches) >= MAX_MATCHES
        for match in matches:
            if time.perf_counter() > deadline:
                raise MappingError(too_slow)
            m = [0] * len(zr)
            for p, r in enumerate(match):
                m[r] = p
            n_matches += 1
            key = (round(_score(reactant, product, m), 6), m)
            if best is None or key < best[0]:
                best = (key, sorted(formed), sorted(broken))
    if best is None:
        return None
    (_, m), formed, broken = best
    if truncated:
        logger.warning("mapping scored only the first %d isomorphisms of a rearrangement", MAX_MATCHES)
    return MappingResult(m, formed, broken, n_matches, n_rearr, truncated)


def _check_atoms(reactant: Side, product: Side) -> None:
    zr, zp = _z(reactant.graph), _z(product.graph)
    if sorted(zr) != sorted(zp):
        raise MappingError("reactants and products do not contain the same atoms")
    if species.has_metal(zr):
        raise MappingError("reactions with a metal are not supported: bonds to metals are not perceived")


def _isomorphic(a, b) -> bool:
    return a.GetNumBonds() == b.GetNumBonds() and a.HasSubstructMatch(b)


def map_reaction(reactants: list, products: list, mapped_smiles: Optional[str] = None) -> MappingResult:
    """Mapping of the reactant xyz blocks onto the product ones, or from *mapped_smiles* when given."""
    reactant, product = side(reactants), side(products)
    _check_atoms(reactant, product)
    if mapped_smiles:
        return from_mapped_smiles(mapped_smiles, reactant, product)
    deadline = time.perf_counter() + TIME_LIMIT_S
    min_form, min_break = bond_changes(reactant, product)
    nf, nb = sum(min_form.values()), sum(min_break.values())
    _limit(nf, nb)
    if not (nf or nb) and _isomorphic(reactant.graph, product.graph):
        raise MappingError(f"reactants and products have the same bonds: for a transfer between equivalent atoms "
                           f"{_ASK}")
    too_slow = f"ambiguous: no answer within {TIME_LIMIT_S} s; {_ASK}"
    # the fewest changes first, at least one; then bonds of one element pair broken and re-formed
    for exchange in range(0 if nf or nb else 1, MAX_BONDS - max(nf, nb) + 1):
        found = _best(reactant, product, rearrangements(reactant, product, deadline, exchange), deadline, too_slow)
        if found is not None:
            return found
    raise MappingError(f"no mapping with at most {MAX_BONDS} formed and {MAX_BONDS} broken bonds; {_ASK}")


def _parse(text: str, name: str):
    """Mapped SMILES of one side, H kept as atoms, and its atoms by map number."""
    from rdkit import Chem, rdBase

    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.sanitize = False
    quiet = rdBase.BlockLogs()  # noqa: F841 - logs stay blocked while it lives
    mol = Chem.MolFromSmiles(text, params)
    if mol is None:
        raise MappingError(f"the {name} side of the mapped SMILES is unreadable")
    mol.UpdatePropertyCache(strict=False)
    numbers = {}
    for atom in mol.GetAtoms():
        label = f"atom {atom.GetIdx() + 1} ({atom.GetSymbol()}) of the {name} side"
        if atom.GetAtomMapNum() <= 0:
            raise MappingError(f"{label} has no map number")
        if atom.GetTotalNumHs():
            raise MappingError(f"{label} carries implicit H: write every H as [H:n]")
        if atom.GetAtomMapNum() in numbers:
            raise MappingError(f"map number {atom.GetAtomMapNum()} occurs twice on the {name} side")
        numbers[atom.GetAtomMapNum()] = atom.GetIdx()
    return connectivity._graph(mol), numbers


def _same_graph(parsed, geometry, name: str) -> None:
    """Refuse unless the parsed side's element graph is the species' graph."""
    if connectivity._formula(parsed) != connectivity._formula(geometry):
        raise MappingError(f"the {name} side of the mapped SMILES is {connectivity._formula(parsed)}, "
                           f"the {name} species are {connectivity._formula(geometry)}")
    before, after = connectivity._bond_counts(parsed), connectivity._bond_counts(geometry)
    for pair in sorted(set(before) | set(after)):
        if before[pair] != after[pair]:
            raise MappingError(f"the {name} side of the mapped SMILES does not match the {name} species: "
                               f"{pair} bonds {before[pair]} in the SMILES vs {after[pair]} in the geometries")
    if not geometry.HasSubstructMatch(parsed):
        raise MappingError(f"the {name} side of the mapped SMILES does not match the {name} species: "
                           "bonds arranged differently")


def from_mapped_smiles(text: str, reactant: Side, product: Side) -> MappingResult:
    """Mapping whose bond changes are those of the mapped reaction SMILES *text*."""
    if text.count(">>") != 1:
        raise MappingError("a mapped SMILES is 'reactants>>products'")
    left, right = text.split(">>")
    rgraph, rnum = _parse(left, "reactant")
    pgraph, pnum = _parse(right, "product")
    for k in sorted(rnum):
        if k not in pnum:
            raise MappingError(f"map number {k} is missing on the product side")
        zr, zp = rgraph.GetAtomWithIdx(rnum[k]).GetSymbol(), pgraph.GetAtomWithIdx(pnum[k]).GetSymbol()
        if zr != zp:
            raise MappingError(f"map number {k} is {zr} on the reactant side but {zp} on the product side")
    if extra := sorted(set(pnum) - set(rnum)):
        raise MappingError(f"map number {extra[0]} is missing on the reactant side")
    _same_graph(rgraph, reactant.graph, "reactant")
    _same_graph(pgraph, product.graph, "product")

    rkey, pkey = {i: k for k, i in rnum.items()}, {i: k for k, i in pnum.items()}
    before = {frozenset(rkey[i] for i in e) for e in _edges(rgraph)}
    after = {frozenset(pkey[i] for i in e) for e in _edges(pgraph)}
    if before == after:
        raise MappingError("the mapped SMILES changes no bond")
    _limit(len(after - before), len(before - after))
    deadline = time.perf_counter() + TIME_LIMIT_S
    seen = set()
    matches = reactant.graph.GetSubstructMatches(rgraph, uniquify=False, maxMatches=MAX_MATCHES)
    for match in matches:
        at = {k: match[i] for k, i in rnum.items()}
        seen.add((tuple(sorted(_bond(*(at[k] for k in e)) for e in after - before)),
                  tuple(sorted(_bond(*(at[k] for k in e)) for e in before - after))))
    found = _best(reactant, product, sorted(seen), deadline,
                  f"the mapped SMILES took more than {TIME_LIMIT_S} s to apply: the species are too symmetric")
    if found is None:
        raise MappingError("the mapped SMILES does not turn the reactant species into the product species")
    if len(matches) >= MAX_MATCHES and not found.truncated:
        logger.warning("mapped SMILES applied through only the first %d reactant isomorphisms", MAX_MATCHES)
        found = found._replace(truncated=True)
    return found
