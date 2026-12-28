"""autodft.ts.species: pickable species, spin coupling and product candidates."""

from __future__ import annotations

import json
from collections import Counter
from fractions import Fraction

import pytest

from autodft.extraction import extractor
from autodft.extraction.extractor import ConformerResult
from autodft.models import (
    ComputationHeader, ComputationTask, Molecule, MoleculeGeometry, MoleculeState, TaskStatus, TaskType,
)
from autodft.ts import species

XYZ = "3\n\nO 0 0 0\nH 1 0 0\nH 0 1 0\n"


def _sp(i, formula, charge=0, m=1, family=("f",), version="7.0"):
    return {"state_id": i, "formula": Counter(formula), "charge": charge, "multiplicity": m,
            "family_key": family, "orca_version": version}


def test_spin_set():
    assert species.spin_set([1]) == {Fraction(0)}
    assert species.spin_set([2, 2]) == {Fraction(0), Fraction(1)}
    assert species.spin_set([3, 2]) == {Fraction(1, 2), Fraction(3, 2)}


@pytest.mark.parametrize("react, prod, allowed", [
    ([1, 1], [1], [1]),
    ([2, 1], [2], [2]),
    ([2, 2], [1], [1]),
    ([2, 2], [2, 2], [1, 3]),
    ([3, 1], [1], []),
    ([3], [1], []),
])
def test_allowed_multiplicities_table(react, prod, allowed):
    assert species.allowed_multiplicities(react, prod) == allowed


def test_open_shell_singlet_warning():
    assert species.open_shell_singlet_warning([2, 2], 1)
    assert not species.open_shell_singlet_warning([2, 2], 3)
    assert not species.open_shell_singlet_warning([1, 1], 1)
    assert not species.open_shell_singlet_warning([2], 1)


def test_formula_and_submultiset():
    assert species.formula(XYZ) == Counter({"O": 1, "H": 2})
    assert species.is_submultiset(Counter("H"), Counter({"O": 1, "H": 2}))
    assert not species.is_submultiset(Counter({"H": 3}), Counter({"O": 1, "H": 2}))


def test_element_coverage():
    assert species.gxtb_covers(["H", "C", "Br", "Ce"])
    assert not species.gxtb_covers(["H", "Pm"])
    assert species.gxtb_covers(["Hf"]) and not species.gxtb_covers(["Th"])
    assert species.gxtb_covers([92, 1]) and not species.gxtb_covers([90])
    assert species.has_metal(["C", "Fe"]) and not species.has_metal(["C", "H", "Cl"])


def _ids(found, size=None):
    return sorted((tuple(s["state_id"] for s in c.products), tuple(c.allowed)) for c in found if size in (None, len(c.products)))


def test_candidates_singles_and_pairs():
    a, b, c = _sp(1, "CH"), _sp(2, "H"), _sp(3, "CHH")
    d = _sp(4, "CHH")
    found = species.candidates([a, b, c, d], [a, b])
    assert _ids(found) == [((3,), (1,)), ((4,), (1,))]


def test_candidates_same_species_twice_and_b_equals_c():
    a, c = _sp(1, "H"), _sp(2, "HH")
    assert _ids(species.candidates([a, c], [a, a])) == [((2,), (1,))]
    h = _sp(3, "H")
    assert ((3, 3), (1,)) in _ids(species.candidates([a, c, h], [c]))


def test_candidates_reactants_excluded_and_two_to_two():
    a, b, c, d = _sp(1, "C"), _sp(2, "O"), _sp(3, "C"), _sp(4, "O")
    found = species.candidates([a, b, c, d], [a, b])
    assert _ids(found) == [((1, 4), (1,)), ((2, 3), (1,)), ((3, 4), (1,))]
    assert _ids(species.candidates([a, b], [a, b])) == []


def test_candidates_filters_spin_family_version_charge():
    a, b = _sp(1, "H", m=2), _sp(2, "H", m=2)
    assert _ids(species.candidates([a, b, _sp(3, "HH", m=3)], [a, b]), 1) == [((3,), (3,))]
    for odd in (_sp(3, "HH", m=5), _sp(3, "HH", family=("g",)), _sp(3, "HH", version="6.1"),
                _sp(3, "HH", charge=1)):
        assert _ids(species.candidates([a, b, odd], [a, b]), 1) == []
    mixed = _sp(5, "H", m=2, version="6.1")
    assert species.candidates([a, b, mixed], [a, mixed]) == []


@pytest.fixture()
def project(session, monkeypatch):
    header = ComputationHeader(header_text="!B3LYP Opt Freq\n")
    session.add(header)
    session.commit()
    ids = dict(confsearch_header_id=header.id, optimization_header_id=header.id,
               singlepoint_header_id=header.id)
    energies = {}

    def make(smiles, kind=None, meta=None, desc="S0", m=1, q=0, sp=True, status=TaskStatus.successful,
             extra=None):
        mol = Molecule(smiles=smiles, project_name="nho/p", priority=7, kind=kind)
        session.add(mol)
        session.commit()
        st = MoleculeState(molecule_id=mol.id, description=desc, multiplicity=m, charge=q,
                           metadata_json=json.dumps(meta or {}), **ids)
        session.add(st)
        session.commit()
        opt = ComputationTask(task_type=TaskType.optimization, status=status, state_id=st.id,
                              header_id=header.id, has_followups=False)
        session.add(opt)
        session.commit()
        geom = MoleculeGeometry(state_id=st.id, xyz_data=XYZ, origin_task_id=opt.id)
        session.add(geom)
        session.commit()
        opt.output_geometry_id = geom.id
        session.add(opt)
        if extra is not None:
            session.add(ComputationTask(task_type=TaskType.singlepoint, status=extra, state_id=st.id,
                                        header_id=header.id, depends_on_task_id=opt.id, has_followups=False))
        session.commit()
        energies[st.id] = (opt.id, -1.0 if sp else None, -0.9)
        return mol, st

    def results(session, mol, state):
        opt, e, g = energies[state.id]
        return [ConformerResult(molecule_id=mol.id, smiles=mol.smiles, state=state.description,
                                conformer_index=1, opt_task_id=opt, e_singlepoint=e, e_combined=g)]

    monkeypatch.setattr(extractor, "extract_state_results", results)
    return make


def test_species_of_project(session, project):
    mol, st = project("O", meta={"orca_version": "7.0", "advanced": {"confsearch": {}}}, extra=TaskStatus.successful)
    project("O", kind="ts", extra=TaskStatus.successful)
    [entry] = species.species_of_project(session, "nho/p")
    assert entry["state_id"] == st.id and entry["molecule_id"] == mol.id
    assert (entry["smiles"], entry["description"], entry["charge"], entry["multiplicity"]) == ("O", "S0", 0, 1)
    assert entry["formula"] == Counter({"O": 1, "H": 2}) and entry["priority"] == 7
    assert entry["orca_version"] == "7.0" and entry["xyz"] == XYZ
    assert (entry["e_sp"], entry["g"]) == (-1.0, -0.9)
    assert entry["family_key"][0] == (st.confsearch_header_id, st.optimization_header_id, st.singlepoint_header_id)
    assert entry["family_key"][2] == "7.0"


def test_legacy_state_is_on_61(session, project):
    project("O", extra=TaskStatus.successful)
    [entry] = species.species_of_project(session, "nho/p")
    assert entry["orca_version"] == "6.1"


def test_unfinished_or_unusable_states_are_left_out_with_a_reason(session, project):
    _, open_ = project("O", extra=TaskStatus.pending)
    _, nosp = project("C", sp=False, extra=TaskStatus.successful)
    _, good = project("N", extra=TaskStatus.successful)
    entries, skipped = species.species_report(session, "nho/p")
    assert [e["state_id"] for e in entries] == [good.id]
    assert set(skipped) == {open_.id, nosp.id} and all(skipped.values())


def test_broken_conformer_is_left_out(session, project, monkeypatch):
    _, st = project("O", extra=TaskStatus.successful)
    monkeypatch.setattr("autodft.extraction.results.connectivity_by_task",
                        lambda s, ids: {i: {"lost": [[0, 1]]} for i in ids})
    assert species.species_of_project(session, "nho/p") == []



def test_pair_equal_to_reactants_dropped_in_a_larger_pool():
    a, b, c, d = _sp(1, "C"), _sp(2, "O"), _sp(3, "N"), _sp(4, "CO")
    found = species.candidates([a, b, c, d], [a, b])
    assert _ids(found) == [((4,), (1,))]


def test_lone_reactant_without_candidates():
    a = _sp(1, "CH")
    assert species.candidates([a], [a]) == []
    assert species.candidates([a, _sp(2, "H")], [a]) == []
    assert species.candidates([a, _sp(2, "CH", m=3)], [a]) == []


def test_state_with_successful_followups_is_not_finished(session, project):
    from sqlmodel import select

    _, st = project("O", extra=TaskStatus.successful)
    opt = session.exec(select(ComputationTask).where(ComputationTask.state_id == st.id,
                                                      ComputationTask.task_type == TaskType.optimization)).one()
    opt.has_followups = True
    session.add(opt)
    session.commit()
    entries, skipped = species.species_report(session, "nho/p")
    assert entries == [] and st.id in skipped


def test_failed_optimisation_is_not_pickable(session):
    header = ComputationHeader(header_text="!B3LYP Opt Freq\n")
    session.add(header)
    session.commit()
    mol = Molecule(smiles="O", project_name="nho/p")
    session.add(mol)
    session.commit()
    st = MoleculeState(molecule_id=mol.id, description="S0", multiplicity=1, charge=0, metadata_json="{}",
                       confsearch_header_id=header.id, optimization_header_id=header.id,
                       singlepoint_header_id=header.id)
    session.add(st)
    session.commit()
    session.add(ComputationTask(task_type=TaskType.optimization, status=TaskStatus.failed, state_id=st.id,
                                header_id=header.id, has_followups=False))
    session.commit()
    entries, skipped = species.species_report(session, "nho/p")
    assert entries == [] and st.id in skipped
