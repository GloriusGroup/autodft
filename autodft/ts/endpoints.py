"""Starting geometries of a reaction's endpoints and the constraints of the g-xTB optimisations that build them.

Everything is in reactant atom order (the reactant species joined in input order), 0-based.
"""

from __future__ import annotations

import itertools
import math
from typing import Iterable, NamedTuple, Optional, Sequence, Union

import numpy as np

from autodft.ts.mapping import MappingResult, _bond, _edges, kabsch, side

STRETCH = 3.2  # Å: formed bonds of 2->1, broken bonds of 1->2
APPROACH = 3.0  # Å: 2->2 placement, formed bonds of the reactant complex, broken ones of the product complex
RETRY_STRETCH = 3.5
MIN_CONTACT = 1.8  # Å: closest allowed contact between the fragments of a complex
_SPINS = 12  # trial turns of B about the approach axis
_PLANAR = 0.1  # Å: an active atom this close to its neighbours' centroid is approached along their plane's normal
_CLASH = 0.8  # Å: a placement with a closer contact is refused


class EndpointError(ValueError):
    """A reaction whose endpoints cannot be built, with the reason."""


class Endpoints(NamedTuple):
    kind: str  # "1to1" | "2to1" | "1to2" | "2to2"
    reactant: Optional[str]  # reactant end as is; None: built by the constrained optimisation
    product: Optional[str]  # product end as is; None: built by the constrained optimisation
    start: Optional[str]  # input of the first constrained optimisation (None for 1to1)
    constraints: list  # ("B", i, j, r) of that optimisation; 2to2: the formed bonds between the reactants
    pc_constraints: list  # 2to2: product complex, optimised from the reactant complex
    reactant_bonds: set  # expected graph of the reactant end
    product_bonds: set  # expected graph of the product end
    reactant_fragments: list  # species index per atom
    product_fragments: list


def kind(n_reactants: int, n_products: int) -> str:
    if n_reactants not in (1, 2) or n_products not in (1, 2):
        raise EndpointError(f"{n_reactants} reactants and {n_products} products: each side takes 1 or 2 species")
    return f"{n_reactants}to{n_products}"


def _read(xyzs: Union[str, Iterable[str]]) -> tuple:
    """Symbols, coordinates and first comment of one xyz block or several joined."""
    symbols, coords, comments = [], [], []
    for xyz in [xyzs] if isinstance(xyzs, str) else xyzs:
        lines = xyz.splitlines()
        n = int(lines[0])
        comments.append(lines[1].strip() if len(lines) > 1 else "")
        for row in lines[2:2 + n]:
            parts = row.split()
            symbols.append(parts[0])
            coords.append([float(v) for v in parts[1:4]])
    return symbols, np.array(coords, dtype=float).reshape(-1, 3), comments[0] if comments else ""


def _block(symbols: list, coords: np.ndarray, comment: str) -> str:
    rows = [f"{s} {x:.6f} {y:.6f} {z:.6f}" for s, (x, y, z) in zip(symbols, coords)]
    return f"{len(symbols)}\n{comment}\n" + "\n".join(rows) + "\n"


def renumber(product_xyz: Union[str, Iterable[str]], mapping: Sequence[int], comment: Optional[str] = None) -> str:
    """The product (one block or several joined) in reactant order: atom r is product atom mapping[r]."""
    symbols, coords, kept = _read(product_xyz)
    order = list(mapping)
    return _block([symbols[p] for p in order], coords[order], kept if comment is None else comment)


def kabsch_onto(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """*p* rigidly moved onto *q* (same atom order)."""
    r, pc, qc = kabsch(p, q)
    return (p - pc) @ r.T + qc


def bonds(xyzs: Iterable[str]) -> set:
    """Bonds of the species *xyzs* joined in order, as the connectivity check perceives them."""
    return _edges(side(xyzs).graph)


def graph_ok(xyz: str, expected: Iterable[tuple]) -> bool:
    return bonds([xyz]) == set(expected)


def min_contact(xyz: str, fragments: Sequence[int]) -> float:
    """Shortest distance between atoms of different fragments; inf for one fragment."""
    _, x, _ = _read(xyz)
    frag = np.asarray(fragments)
    d = np.linalg.norm(x[:, None] - x[None], axis=-1)
    between = frag[:, None] != frag[None]
    return float(d[between].min()) if between.any() else math.inf


def _turn(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotation taking unit vector *u* onto unit vector *v*."""
    c = float(u @ v)
    if c > 1 - 1e-9:
        return np.eye(3)
    if c < -1 + 1e-9:
        axis = np.cross(u, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(u, [0.0, 1.0, 0.0])
        return _about(axis / np.linalg.norm(axis), math.pi)
    k = np.cross(u, v)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + kx + kx @ kx / (1 + c)


def _about(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation by *angle* about unit vector *axis*."""
    kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * kx @ kx


def _outward(xyz: str, coords: np.ndarray, active: Sequence[int]) -> tuple:
    """Centroid of the *active* atoms and the unit direction from which a partner approaches it.

    From the neighbours' centroid through the active atoms; for a planar centre (offset below _PLANAR)
    the normal of the neighbours' plane, on the side with more room.
    """
    graph = side([xyz]).graph
    point = coords[list(active)].mean(0)
    near = sorted({n.GetIdx() for i in active for n in graph.GetAtomWithIdx(i).GetNeighbors()} - set(active))
    if not near:
        v = point - coords.mean(0)
        return point, v / np.linalg.norm(v) if np.linalg.norm(v) > 1e-6 else np.array([1.0, 0.0, 0.0])
    v = point - coords[near].mean(0)
    if np.linalg.norm(v) >= _PLANAR:
        return point, v / np.linalg.norm(v)
    plane = coords[near + list(active)]
    normal = np.linalg.svd(plane - plane.mean(0))[2][-1]
    others = np.delete(coords, list(active), axis=0)
    room = [float(np.linalg.norm(others - (point + 2.0 * n), axis=1).min()) for n in (normal, -normal)]
    return point, normal if room[0] >= room[1] else -normal


def place(a: str, b: str, active_a: Sequence[int], active_b: Sequence[int], distance: float = APPROACH,
          pairs: Sequence[tuple] = (), comment: str = "reactant pair, placed") -> str:
    """A then B in one block: B's active atoms *distance* from A's along A's outward direction, facing A.

    B is turned about that axis to bring the (A atom, B atom) *pairs* closest to *distance*, then to the
    widest contact, among the turns without a contact below _CLASH.
    """
    sa, xa, _ = _read(a)
    sb, xb, _ = _read(b)
    pa, ua = _outward(a, xa, active_a)
    pb, ub = _outward(b, xb, active_b)
    faced = (xb - pb) @ _turn(ub, -ua).T
    best = None
    for k in range(_SPINS):
        x = faced @ _about(ua, 2 * math.pi * k / _SPINS).T + pa + distance * ua
        contact = float(np.linalg.norm(xa[:, None] - x[None], axis=-1).min())
        if contact < _CLASH:
            continue
        miss = sum((float(np.linalg.norm(xa[i] - x[j])) - distance) ** 2 for i, j in pairs)
        key = (round(miss, 6), -round(contact, 6))
        if best is None or key < best[0]:
            best = (key, x)
    if best is None:
        raise EndpointError(f"the two reactants cannot be placed without a contact below {_CLASH} Å")
    return _block(sa + sb, np.vstack([xa, best[1]]), comment)


def _settle_h(px: np.ndarray, rx: np.ndarray, symbols: list, kept: set, fixed: set) -> np.ndarray:
    """*px* aligned onto *rx*, each atom's terminal H (on it on both sides, not reacting) in their closest order."""
    heavy = [i for i, s in enumerate(symbols) if s != "H"]
    fit = heavy if len(heavy) >= 3 else list(range(len(symbols)))
    r, pc, qc = kabsch(px[fit], rx[fit])
    x = (px - pc) @ r.T + qc
    degree = {}
    for e in kept:
        for i in e:
            degree[i] = degree.get(i, 0) + 1
    sets: dict = {}
    for i, j in sorted(kept):
        for h, a in ((i, j), (j, i)):
            if symbols[h] == "H" and symbols[a] != "H" and h not in fixed and degree[h] == 1:
                sets.setdefault(a, []).append(h)
    order = list(range(len(symbols)))
    for hs in sets.values():
        best = min(itertools.permutations(hs), key=lambda p: (float(((x[list(p)] - rx[hs]) ** 2).sum()), p))
        for h, p in zip(hs, best):
            order[h] = p
    return kabsch_onto(px[order], rx)


def settled_rmsd(a: str, b: str) -> float:
    """All-atom RMSD of *a* onto *b* after relabelling each atom's terminal H (a rotated methyl is the same geometry)."""
    symbols, pa, _ = _read(a)
    pb = _read(b)[1]
    x = _settle_h(pa, pb, symbols, bonds([a]) & bonds([b]), set())
    return float(np.sqrt(((x - pb) ** 2).sum(1).mean()))


def _pull(pairs: Iterable[tuple], r: float) -> list:
    return [("B", i, j, r) for i, j in pairs]


def _hold(pairs: Iterable[tuple], coords: np.ndarray) -> list:
    """Constraints keeping *pairs* at their length in *coords*."""
    return [("B", i, j, round(float(np.linalg.norm(coords[i] - coords[j])), 3)) for i, j in pairs]


def build(reactants: list, products: list, result: MappingResult, stretch: Optional[float] = None) -> Endpoints:
    """Endpoints of the reaction *reactants* -> *products* (xyz blocks) under the mapping *result*.

    *stretch* replaces STRETCH (2to1, 1to2) or APPROACH (2to2); a retry passes RETRY_STRETCH.
    """
    what = kind(len(reactants), len(products))
    rside, pside = side(reactants), side(products)
    to_reactant = {p: r for r, p in enumerate(result.mapping)}
    rbonds = _edges(rside.graph)
    pbonds = {_bond(to_reactant[i], to_reactant[j]) for i, j in _edges(pside.graph)}
    rfrag, pfrag = list(rside.fragment), [pside.fragment[p] for p in result.mapping]
    symbols, rx, _ = _read(reactants)
    ordered = renumber(products, result.mapping, "product in reactant order")
    _, px, _ = _read(ordered)
    reactant_block = _block(symbols, rx, "reactant" if len(reactants) == 1 else "reactants")
    common = dict(reactant_bonds=rbonds, product_bonds=pbonds, reactant_fragments=rfrag, product_fragments=pfrag)

    if what == "1to1":
        fixed = {i for e in result.formed + result.broken for i in e}
        aligned = _block(symbols, _settle_h(px, rx, symbols, rbonds & pbonds, fixed),
                         "product in reactant order, aligned")
        return Endpoints(what, reactant_block, aligned, None, [], [], **common)
    if what == "2to1":
        cons = _pull(result.formed, stretch or STRETCH) + _hold(result.broken, rx)
        return Endpoints(what, None, ordered, ordered, cons, [], **common)
    if what == "1to2":
        cons = _pull(result.broken, stretch or STRETCH) + _hold(result.formed, px)
        return Endpoints(what, reactant_block, None, reactant_block, cons, [], **common)

    between = [(i, j) for i, j in result.formed if rfrag[i] != rfrag[j]]
    if not between:
        raise EndpointError("no bond forms between the two reactants: not one elementary step")
    n_a = rfrag.count(0)
    start = place(reactants[0], reactants[1], sorted({i for i, _ in between}), sorted({j - n_a for _, j in between}),
                  stretch or APPROACH, [(i, j - n_a) for i, j in between])
    rc = _pull(between, stretch or APPROACH)
    pc = _hold(result.formed, px) + _pull(result.broken, stretch or APPROACH)
    return Endpoints(what, None, None, start, rc, pc, **common)
