"""autodft.ts.mapping: atom mapping between a reaction's reactants and products."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from autodft.ts import mapping
from autodft.ts.mapping import MappingError

FIXTURES = Path(__file__).parent / "fixtures" / "ts"


def _xyz(name: str) -> str:
    return (FIXTURES / f"{name}.xyz").read_text()


def _map(reactants, products, smiles=None):
    return mapping.map_reaction([_xyz(n) for n in reactants], [_xyz(n) for n in products], smiles)


def _isolated(n: int, pairs: bool) -> str:
    """n H atoms, either far apart or as n/2 H2 molecules."""
    rows = [f"H {10.0 * (i // 2 if pairs else i)} 0 {0.74 * (i % 2) if pairs else 0}" for i in range(n)]
    return f"{n}\n\n" + "\n".join(rows) + "\n"


def _mapped(smiles: str, numbers) -> str:
    """*smiles* with explicit H per species (as the fixtures), atom i numbered numbers[i]."""
    parts = [Chem.AddHs(Chem.MolFromSmiles(s)) for s in smiles.split(".")]
    mol = parts[0] if len(parts) == 1 else Chem.CombineMols(*parts)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(numbers[atom.GetIdx()])
    return Chem.MolToSmiles(mol)


def test_diels_alder_forms_two_terminal_cc_bonds():
    found = _map(["butadiene", "ethylene"], ["cyclohexene"])
    assert found.n_rearrangements == 2
    assert found.broken == []
    assert found.formed in ([(0, 10), (3, 11)], [(0, 11), (3, 10)])
    assert sorted(found.mapping) == list(range(16))


def test_diels_alder_mapping_is_deterministic():
    assert _map(["butadiene", "ethylene"], ["cyclohexene"]) == _map(["butadiene", "ethylene"], ["cyclohexene"])


def test_retro_diels_alder_breaks_the_two_allylic_bonds():
    found = _map(["cyclohexene"], ["butadiene", "ethylene"])
    assert found.n_rearrangements == 1
    assert found.formed == []
    # cyclohexene C0=C1: the CH2-CH2 that leaves is C3-C4, cut from C2 and C5
    assert found.broken == [(2, 3), (4, 5)]
    assert {found.mapping[3], found.mapping[4]} == {10, 11}


def test_tautomer_moves_the_hydroxyl_h_to_carbon():
    found = _map(["vinyl_alcohol"], ["acetaldehyde"])
    assert found.formed == [(0, 6)]
    assert found.broken == [(2, 6)]
    assert found.n_matches == 6


def test_symmetric_methyl_h_follow_their_3d_positions():
    # the fixture is taut/product.xyz reordered [2, 1, 0, 5, 6, 3, 4] and rotated
    assert _map(["vinyl_alcohol"], ["acetaldehyde"]).mapping == [2, 1, 0, 5, 6, 3, 4]


def test_hcn_to_hnc():
    found = _map(["hcn"], ["hnc"])
    assert (found.formed, found.broken, found.n_matches) == ([(1, 2)], [(0, 2)], 1)
    assert found.mapping == [2, 1, 0]


def test_sn2_two_to_two():
    found = _map(["chloromethane", "fluoride"], ["fluoromethane", "chloride"])
    assert found.formed == [(0, 5)]
    assert found.broken == [(0, 1)]
    # the methyl umbrella inverts, so a proper rotation fits it with two H swapped either way
    assert [found.mapping[i] for i in (0, 1, 5)] == [1, 5, 0]
    assert sorted(found.mapping[2:5]) == [2, 3, 4]


METHANE = "5\n\nC 0 0 0\nH 0.63 0.63 0.63\nH -0.63 -0.63 0.63\nH -0.63 0.63 -0.63\nH 0.63 -0.63 -0.63\n"
METHYL = "4\n\nC 4 0 0\nH 5.08 0 0\nH 3.46 0.94 0\nH 3.46 -0.94 0\n"


def test_identical_sides_ask_for_a_mapped_smiles():
    with pytest.raises(MappingError, match="same bonds.*mapped SMILES"):
        mapping.map_reaction([METHANE, METHYL], [METHYL, METHANE])
    with pytest.raises(MappingError, match="same bonds"):
        _map(["vinyl_alcohol"], ["vinyl_alcohol"])


def test_degenerate_h_transfer_by_mapped_smiles():
    text = ("[C:1]([H:2])([H:3])([H:4])[H:5].[C:6]([H:7])([H:8])[H:9]>>"
            "[C:1]([H:2])([H:3])[H:4].[C:6]([H:5])([H:7])([H:8])[H:9]")
    found = mapping.map_reaction([METHANE, METHYL], [METHYL, METHANE], text)
    (c, h), = found.broken
    assert (c, found.formed) == (0, [(h, 5)])


def test_h_transfer_between_different_carbons_is_found():
    ethane = ("8\n\nC 0 0 0\nC 1.53 0 0\nH -0.39 1.03 0\nH -0.39 -0.51 0.89\nH -0.39 -0.51 -0.89\n"
              "H 1.92 -1.03 0\nH 1.92 0.51 0.89\nH 1.92 0.51 -0.89\n")
    ethyl = ("7\n\nC 0 0 0\nC 1.49 0 0\nH -0.39 1.03 0\nH -0.39 -0.51 0.89\nH -0.39 -0.51 -0.89\n"
             "H 2.03 -0.94 0\nH 2.03 0.94 0\n")
    found = mapping.map_reaction([ethane, METHYL], [ethyl, METHANE])
    assert len(found.formed) == len(found.broken) == 1
    assert found.formed[0][1] == 8 and found.broken[0][0] in (0, 1)


def test_match_cap_is_reported(monkeypatch):
    assert not _map(["butadiene", "ethylene"], ["cyclohexene"]).truncated
    monkeypatch.setattr(mapping, "MAX_MATCHES", 4)
    found = _map(["butadiene", "ethylene"], ["cyclohexene"])
    assert found.truncated and found.n_matches == 8


def test_override_time_limit_does_not_ask_for_a_mapped_smiles(monkeypatch):
    monkeypatch.setattr(mapping, "TIME_LIMIT_S", 0)
    with pytest.raises(MappingError, match="mapped SMILES took more than") as err:
        _map(["hcn"], ["hnc"], "[H:3][C:1]#[N:2]>>[C-:1]#[N+:2][H:3]")
    assert "give a mapped SMILES" not in str(err.value)


def test_mapped_smiles_without_a_bond_change_is_refused():
    with pytest.raises(MappingError, match="changes no bond"):
        _map(["hcn"], ["hcn"], "[H:3][C:1]#[N:2]>>[H:3][C:1]#[N:2]")


def test_mapped_smiles_needs_one_arrow():
    with pytest.raises(MappingError, match="reactants>>products"):
        _map(["hcn"], ["hnc"], "[H:3][C:1]#[N:2]")


def test_more_than_three_formed_bonds_is_refused():
    with pytest.raises(MappingError, match="4 formed / 0 broken"):
        mapping.map_reaction([_isolated(8, pairs=False)], [_isolated(8, pairs=True)])


def test_more_than_three_broken_bonds_is_refused():
    with pytest.raises(MappingError, match="0 formed / 4 broken"):
        mapping.map_reaction([_isolated(8, pairs=True)], [_isolated(8, pairs=False)])


def test_different_atoms_are_refused():
    with pytest.raises(MappingError, match="same atoms"):
        _map(["hcn"], ["ethylene"])


def test_metal_is_refused():
    nacl = "2\n\nNa 0 0 0\nCl 2.4 0 0\n"
    with pytest.raises(MappingError, match="metal"):
        mapping.map_reaction([nacl], ["1\n\nNa 0 0 0\n", "1\n\nCl 5 0 0\n"])


def test_candidate_cap_asks_for_a_mapped_smiles(monkeypatch):
    monkeypatch.setattr(mapping, "MAX_CANDIDATE_SETS", 3)
    with pytest.raises(MappingError, match="ambiguous.*mapped SMILES"):
        _map(["butadiene", "ethylene"], ["cyclohexene"])


def test_time_limit_asks_for_a_mapped_smiles(monkeypatch):
    monkeypatch.setattr(mapping, "TIME_LIMIT_S", 0)
    with pytest.raises(MappingError, match="ambiguous.*mapped SMILES"):
        _map(["butadiene", "ethylene"], ["cyclohexene"])


def test_diels_alder_maps_within_two_seconds():
    start = time.perf_counter()
    _map(["butadiene", "ethylene"], ["cyclohexene"])
    assert time.perf_counter() - start < 2


def _da_smiles(found) -> str:
    """Mapped DA SMILES numbering reactant atom r as r + 1 and the product by *found*."""
    product = [0] * 16
    for r, p in enumerate(found.mapping):
        product[p] = r + 1
    return _mapped("C=CC=C.C=C", range(1, 17)) + ">>" + _mapped("C1=CCCCC1", product)


def test_mapped_smiles_reproduces_the_automatic_answer():
    auto = _map(["butadiene", "ethylene"], ["cyclohexene"])
    given = _map(["butadiene", "ethylene"], ["cyclohexene"], _da_smiles(auto))
    assert (given.formed, given.broken, given.mapping) == (auto.formed, auto.broken, auto.mapping)


def _shifted(name: str, dx: float) -> str:
    lines = _xyz(name).splitlines()
    atoms = [f"{e} {float(x) + dx} {y} {z}" for e, x, y, z in (line.split() for line in lines[2:])]
    return "\n".join(lines[:2] + atoms) + "\n"


def test_mapped_smiles_overrides_the_minimal_mechanism():
    # ethylene metathesis: two C-C bonds formed and two broken, which the C-C/C-H counts never ask for
    pair = [_xyz("ethylene"), _shifted("ethylene", 4.0)]
    text = ("[C:1]([H:3])([H:4])=[C:2]([H:5])[H:6].[C:7]([H:9])([H:10])=[C:8]([H:11])[H:12]>>"
            "[C:1]([H:3])([H:4])=[C:7]([H:9])[H:10].[C:2]([H:5])([H:6])=[C:8]([H:11])[H:12]")
    found = mapping.map_reaction(pair, pair, text)
    assert found.broken == [(0, 1), (6, 7)]
    assert len(found.formed) == 2 and all(i < 6 <= j for i, j in found.formed)


def test_mapped_smiles_without_map_number_is_refused():
    text = "[H:3][C:1]#[N:2]>>[C-:1]#[N+:2][H]"
    with pytest.raises(MappingError, match="no map number"):
        _map(["hcn"], ["hnc"], text)


def test_mapped_smiles_with_implicit_h_is_refused():
    with pytest.raises(MappingError, match=r"\[H:n\]"):
        _map(["hcn"], ["hnc"], "[CH:1]#[N:2]>>[C-:1]#[N+:2][H:3]")


def test_mapped_smiles_with_wrong_element_is_refused():
    with pytest.raises(MappingError, match="map number 2 is N on the reactant side but H"):
        _map(["hcn"], ["hnc"], "[H:3][C:1]#[N:2]>>[C-:1]#[N+:3][H:2]")


def test_mapped_smiles_not_matching_the_species_is_refused():
    with pytest.raises(MappingError, match="reactant side.*C-N"):
        _map(["hcn"], ["hnc"], "[H:3][C:1].[N:2]>>[C-:1]#[N+:2][H:3]")


def test_mapped_smiles_hcn():
    found = _map(["hcn"], ["hnc"], "[H:3][C:1]#[N:2]>>[C-:1]#[N+:2][H:3]")
    assert (found.mapping, found.formed, found.broken) == ([2, 1, 0], [(1, 2)], [(0, 2)])


def test_rmsd_aligned_ignores_rigid_motion():
    p = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.5]])
    c, s = np.cos(0.7), np.sin(0.7)
    q = p @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + 3
    assert mapping.rmsd_aligned(p, q) == pytest.approx(0, abs=1e-9)
