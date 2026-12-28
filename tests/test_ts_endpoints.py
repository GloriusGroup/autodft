"""autodft.ts.endpoints: starting geometries and constraint lists of a reaction's endpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from autodft.ts import endpoints, mapping
from autodft.ts.endpoints import EndpointError
from autodft.ts.mapping import MappingResult

FIXTURES = Path(__file__).parent / "fixtures" / "ts"


def _xyz(name: str) -> str:
    return (FIXTURES / f"{name}.xyz").read_text()


def _coords(xyz: str) -> np.ndarray:
    lines = xyz.splitlines()
    return np.array([[float(v) for v in row.split()[1:4]] for row in lines[2:2 + int(lines[0])]])


def _symbols(xyz: str) -> list:
    lines = xyz.splitlines()
    return [row.split()[0] for row in lines[2:2 + int(lines[0])]]


def _build(reactants, products, **kwargs):
    rs, ps = [_xyz(n) for n in reactants], [_xyz(n) for n in products]
    return endpoints.build(rs, ps, mapping.map_reaction(rs, ps), **kwargs)


def _angle(a, b, c) -> float:
    u, v = a - b, c - b
    return float(np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))))


@pytest.mark.parametrize("n, expected", [((1, 1), "1to1"), ((2, 1), "2to1"), ((1, 2), "1to2"), ((2, 2), "2to2")])
def test_kind(n, expected):
    assert endpoints.kind(*n) == expected


@pytest.mark.parametrize("n", [(3, 1), (1, 3), (0, 1)])
def test_kind_refuses_other_stoichiometries(n):
    with pytest.raises(EndpointError, match="1 or 2"):
        endpoints.kind(*n)


def test_renumber_puts_the_product_in_reactant_order():
    found = mapping.map_reaction([_xyz("vinyl_alcohol")], [_xyz("acetaldehyde")])
    out = endpoints.renumber(_xyz("acetaldehyde"), found.mapping)
    assert _symbols(out) == _symbols(_xyz("vinyl_alcohol"))
    assert np.allclose(_coords(out), _coords(_xyz("acetaldehyde"))[found.mapping], atol=1e-6)
    assert out.splitlines()[1] == _xyz("acetaldehyde").splitlines()[1]


def test_renumber_joins_two_products():
    out = endpoints.renumber([_xyz("fluoromethane"), _xyz("chloride")], [1, 5, 2, 3, 4, 0])
    assert _symbols(out) == ["C", "Cl", "H", "H", "H", "F"]


def test_kabsch_onto_is_the_best_rigid_fit():
    p, q = _coords(_xyz("cyclohexene")), _coords(_xyz("cyclohexene"))
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(endpoints.kabsch_onto(p @ turn.T + [1.0, 2.0, 3.0], q), q, atol=1e-6)


def test_one_to_one_aligns_the_renumbered_product_onto_the_reactant():
    ends = _build(["vinyl_alcohol"], ["acetaldehyde"])
    assert ends.kind == "1to1"
    assert np.allclose(_coords(ends.reactant), _coords(_xyz("vinyl_alcohol")), atol=1e-6)
    assert ends.start is None and ends.constraints == [] and ends.pc_constraints == []
    assert _symbols(ends.product) == _symbols(ends.reactant)
    r, p = _coords(ends.reactant), _coords(ends.product)
    direct = float(np.sqrt(((r - p) ** 2).sum(1).mean()))
    assert np.isfinite(direct)
    assert direct == pytest.approx(mapping.rmsd_aligned(p, r), abs=1e-5)
    assert endpoints.graph_ok(ends.product, ends.product_bonds)
    assert endpoints.graph_ok(ends.reactant, ends.reactant_bonds)


def test_one_to_one_undoes_a_swap_of_terminal_h():
    rs, ps = [_xyz("vinyl_alcohol")], [_xyz("acetaldehyde")]
    found = mapping.map_reaction(rs, ps)
    swapped = list(found.mapping)
    swapped[3], swapped[4] = swapped[4], swapped[3]  # the two H that stay on C0, the methyl to be
    one, two = endpoints.build(rs, ps, found), endpoints.build(rs, ps, found._replace(mapping=swapped))
    assert np.allclose(_coords(one.product), _coords(two.product), atol=1e-6)


def test_one_to_one_keeps_the_moving_h():
    rs, ps = [_xyz("vinyl_alcohol")], [_xyz("acetaldehyde")]
    found = mapping.map_reaction(rs, ps)
    swapped = list(found.mapping)
    swapped[3], swapped[6] = swapped[6], swapped[3]  # H6 is the one that moves: not exchangeable
    out = _coords(endpoints.build(rs, ps, found._replace(mapping=swapped)).product)
    moved = endpoints.kabsch_onto(_coords(_xyz("acetaldehyde"))[swapped], _coords(_xyz("vinyl_alcohol")))
    assert np.allclose(out, moved, atol=1e-6)


def test_two_to_one_stretches_the_formed_bonds_of_the_product():
    ends = _build(["butadiene", "ethylene"], ["cyclohexene"])
    assert ends.kind == "2to1"
    assert ends.reactant is None and ends.product == ends.start
    # da2/stretch.inp: {B 3 11 3.2 C} {B 0 10 3.2 C}
    assert ends.constraints == [("B", 0, 10, 3.2), ("B", 3, 11, 3.2)]
    assert ends.pc_constraints == []
    assert _symbols(ends.start) == _symbols(_xyz("butadiene")) + _symbols(_xyz("ethylene"))
    assert endpoints.graph_ok(ends.start, ends.product_bonds)
    assert not endpoints.graph_ok(ends.start, ends.reactant_bonds)
    assert ends.reactant_bonds == ends.product_bonds - {(0, 10), (3, 11)}
    assert ends.reactant_fragments == [0] * 10 + [1] * 6
    assert ends.product_fragments == [0] * 16


def test_two_to_one_retry_stretches_further():
    ends = _build(["butadiene", "ethylene"], ["cyclohexene"], stretch=endpoints.RETRY_STRETCH)
    assert [c[3] for c in ends.constraints] == [3.5, 3.5]


def test_one_to_two_stretches_the_broken_bonds_of_the_reactant():
    ends = _build(["cyclohexene"], ["butadiene", "ethylene"])
    assert ends.kind == "1to2"
    assert ends.product is None and ends.reactant == ends.start
    assert np.allclose(_coords(ends.start), _coords(_xyz("cyclohexene")), atol=1e-6)
    assert ends.constraints == [("B", 2, 3, 3.2), ("B", 4, 5, 3.2)]
    assert endpoints.graph_ok(ends.start, ends.reactant_bonds)
    assert sorted(ends.product_fragments) == [0] * 10 + [1] * 6


def test_place_puts_b_on_the_outward_direction_of_a():
    out = endpoints.place(_xyz("chloromethane"), _xyz("fluoride"), [0], [0], 3.0)
    x = _coords(out)
    assert _symbols(out) == ["C", "Cl", "H", "H", "H", "F"]
    assert np.allclose(x[:5], _coords(_xyz("chloromethane")), atol=1e-6)
    assert np.linalg.norm(x[5] - x[0]) == pytest.approx(3.0, abs=1e-6)
    assert _angle(x[5], x[0], x[1]) > 170  # backside attack, as sn2/crude.xyz
    assert endpoints.min_contact(out, [0] * 5 + [1]) > endpoints.MIN_CONTACT


def test_place_turns_b_to_face_a():
    out = endpoints.place(_xyz("chloromethane"), _xyz("fluoromethane"), [0], [0], 3.0)
    x = _coords(out)
    assert np.linalg.norm(x[5] - x[0]) == pytest.approx(3.0, abs=1e-6)
    assert _angle(x[0], x[5], x[6]) > 170  # B's F points at A's C, its own C behind
    assert endpoints.min_contact(out, [0] * 5 + [1] * 5) > endpoints.MIN_CONTACT
    b = _coords(_xyz("fluoromethane"))
    assert mapping.rmsd_aligned(x[5:], b) < 1e-6  # B moved rigidly


def test_two_to_two_places_the_pair_and_constrains_both_complexes():
    ends = _build(["chloromethane", "fluoride"], ["fluoromethane", "chloride"])
    assert ends.kind == "2to2"
    assert ends.reactant is None and ends.product is None
    x = _coords(ends.start)
    assert np.linalg.norm(x[5] - x[0]) == pytest.approx(3.0, abs=1e-6)
    assert endpoints.min_contact(ends.start, ends.reactant_fragments) > endpoints.MIN_CONTACT
    # sn2/rc.inp: {B 0 5 3.0 C}; sn2/pc.inp: {B 0 5 1.40 C} {B 0 1 3.0 C}
    assert ends.constraints == [("B", 0, 5, 3.0)]
    (b, i, j, r), broken = ends.pc_constraints
    assert (b, i, j) == ("B", 0, 5) and r == pytest.approx(1.40, abs=0.01)
    assert broken == ("B", 0, 1, 3.0)
    assert endpoints.graph_ok(ends.start, ends.reactant_bonds)
    assert ends.product_bonds == ends.reactant_bonds - {(0, 1)} | {(0, 5)}
    assert ends.product_fragments == [0, 1, 0, 0, 0, 0]


def test_two_to_two_retry_places_further():
    ends = _build(["chloromethane", "fluoride"], ["fluoromethane", "chloride"], stretch=3.5)
    assert np.linalg.norm(_coords(ends.start)[5] - _coords(ends.start)[0]) == pytest.approx(3.5, abs=1e-6)
    assert ends.constraints == [("B", 0, 5, 3.5)]
    assert ends.pc_constraints[1] == ("B", 0, 1, 3.5)


def test_two_to_two_does_not_use_the_product_h_order():
    rs = [_xyz("chloromethane"), _xyz("fluoride")]
    ps = [_xyz("fluoromethane"), _xyz("chloride")]
    found = mapping.map_reaction(rs, ps)
    swapped = list(found.mapping)
    swapped[2], swapped[3] = swapped[3], swapped[2]
    one, two = endpoints.build(rs, ps, found), endpoints.build(rs, ps, found._replace(mapping=swapped))
    assert (one.start, one.constraints, one.pc_constraints) == (two.start, two.constraints, two.pc_constraints)


def test_two_to_two_holds_a_bond_the_complexes_keep():
    # H abstraction CH4 + CH3 -> CH3 + CH4: one C-H forms between the species, one breaks inside CH4
    methane = "5\n\nC 0 0 0\nH 0.63 0.63 0.63\nH -0.63 -0.63 0.63\nH -0.63 0.63 -0.63\nH 0.63 -0.63 -0.63\n"
    methyl = "4\n\nC 4 0 0\nH 5.08 0 0\nH 3.46 0.94 0\nH 3.46 -0.94 0\n"
    found = MappingResult([0, 5, 1, 2, 3, 4, 6, 7, 8], [(1, 5)], [(0, 1)], 1, 1)  # H1 moves from C0 to C5
    ends = endpoints.build([methane, methyl], [methyl, methane], found)
    c, h = 0, 1
    assert ends.constraints == [("B", h, 5, 3.0)]
    x = _coords(ends.start)
    assert np.linalg.norm(x[5] - x[h]) == pytest.approx(3.0, abs=1e-6)
    assert _angle(x[c], x[h], x[5]) > 170
    assert endpoints.min_contact(ends.start, ends.reactant_fragments) >= 2.2
    assert ends.pc_constraints[1] == ("B", c, h, 3.0)
    # the planar methyl is attacked along its plane's normal, not in plane
    normal = np.cross(x[6] - x[5], x[7] - x[5])
    approach = x[h] - x[5]
    cos = abs(normal @ approach) / np.linalg.norm(normal) / np.linalg.norm(approach)
    assert np.degrees(np.arccos(min(cos, 1.0))) < 30


def test_planar_centre_is_approached_from_the_roomier_face():
    # pyramidalised a little: the open face is +z, the H lean towards -z
    methyl = "4\n\nC 0 0 0\nH 1.08 0 -0.05\nH -0.54 0.94 -0.05\nH -0.54 -0.94 -0.05\n"
    out = endpoints.place(methyl, _xyz("fluoride"), [0], [0], 3.0)
    assert np.allclose(_coords(out)[4], [0, 0, 3.0], atol=1e-6)


def test_two_bonds_between_the_reactants_face_their_partners():
    ethylene = _xyz("ethylene")
    straight = _coords(endpoints.place(ethylene, ethylene, [0, 1], [0, 1], 3.0, [(0, 0), (1, 1)]))
    crossed = _coords(endpoints.place(ethylene, ethylene, [0, 1], [0, 1], 3.0, [(0, 1), (1, 0)]))
    d = lambda x, i, j: np.linalg.norm(x[i] - x[6 + j])  # noqa: E731
    assert d(straight, 0, 0) < d(straight, 0, 1) and d(straight, 1, 1) < d(straight, 1, 0)
    assert d(crossed, 0, 1) < d(crossed, 0, 0) and d(crossed, 1, 0) < d(crossed, 1, 1)
    assert d(straight, 0, 0) == pytest.approx(3.0, abs=0.3)
    assert endpoints.min_contact(endpoints.place(ethylene, ethylene, [0, 1], [0, 1], 3.0, [(0, 0), (1, 1)]),
                                 [0] * 6 + [1] * 6) > endpoints.MIN_CONTACT


def test_reactant_complex_pulls_only_bonds_between_the_reactants():
    rs = [_xyz("chloromethane"), _xyz("fluoride")]
    ps = [_xyz("fluoromethane"), _xyz("chloride")]
    found = MappingResult([1, 5, 2, 3, 4, 0], [(0, 5), (2, 3)], [(0, 1)], 1, 1)
    ends = endpoints.build(rs, ps, found)
    assert ends.constraints == [("B", 0, 5, 3.0)]
    assert [c[1:3] for c in ends.pc_constraints] == [(0, 5), (2, 3), (0, 1)]


def test_a_clashing_turn_never_beats_a_clear_one():
    a = "4\n\nC 0 0 0\nH 1 0 -0.4\nH -0.5 0.87 -0.4\nH -0.5 -0.87 -0.4\n"
    water = "3\n\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n"
    free = _coords(endpoints.place(a, water, [0], [0], 3.0, [(0, 0), (1, 1)]))
    # an atom of A exactly where the best turn puts B's H1
    x, y, z = free[5]
    blocked = a.replace("4\n", "5\n", 1) + f"Ar {x} {y} {z}\n"
    out = endpoints.place(blocked, water, [0], [0], 3.0, [(0, 0), (1, 1)])
    assert endpoints.min_contact(out, [0] * 5 + [1] * 3) >= 0.8


def test_placement_that_cannot_avoid_a_clash_is_refused():
    # an H sits 0.1 A from the approach point on either face of the planar C
    a = "7\n\nC 0 0 0\nH 1 0 0\nH -0.5 0.87 0\nH -0.5 -0.87 0\nH 0 0 2.9\nH 0 0 -2.9\nH 0 0.3 3.1\n"
    with pytest.raises(EndpointError, match="contact below"):
        endpoints.place(a, _xyz("fluoride"), [0], [0], 3.0)


def test_two_to_two_without_a_bond_between_the_reactants_is_refused():
    rs = [_xyz("chloromethane"), _xyz("fluoride")]
    ps = [_xyz("fluoromethane"), _xyz("chloride")]
    found = MappingResult([1, 5, 2, 3, 4, 0], [(2, 3)], [(0, 1)], 1, 1)
    with pytest.raises(EndpointError, match="no bond forms between the two reactants"):
        endpoints.build(rs, ps, found)


def test_two_to_one_holds_a_broken_bond_at_its_reactant_length():
    # HCN + H2 -> CH2=NH as a 2->1 that also breaks the H-H bond
    hcn = _xyz("hcn")
    h2 = "2\n\nH 5 0 0\nH 5.74 0 0\n"
    imine = ("5\n\nC 0 0 0\nN 1.27 0 0\nH -0.55 0.94 0\nH -0.55 -0.94 0\nH 1.80 0.88 0\n")
    found = mapping.map_reaction([hcn, h2], [imine])
    ends = endpoints.build([hcn, h2], [imine], found)
    assert found.broken == [(3, 4)]
    pulled = [c for c in ends.constraints if c[3] == endpoints.STRETCH]
    assert [c[1:3] for c in pulled] == found.formed
    assert ("B", 3, 4, 0.74) in ends.constraints


def test_graph_ok_detects_a_changed_bond():
    xyz = _xyz("vinyl_alcohol")
    bonds = endpoints.bonds([xyz])
    assert endpoints.graph_ok(xyz, bonds)
    assert not endpoints.graph_ok(xyz, bonds - {min(bonds)})


def test_min_contact_between_fragments():
    xyz = "3\n\nH 0 0 0\nH 0.74 0 0\nF 0 2.5 0\n"
    assert endpoints.min_contact(xyz, [0, 0, 1]) == pytest.approx(2.5)
    assert endpoints.min_contact(xyz, [0, 0, 0]) == float("inf")


def test_written_blocks_are_xyzfile_text():
    out = endpoints.place(_xyz("chloromethane"), _xyz("fluoride"), [0], [0])
    lines = out.splitlines()
    assert lines[0] == "6" and len(lines) == 8 and out.endswith("\n")
    assert lines[2].split()[0] == "C" and len(lines[2].split()) == 4
