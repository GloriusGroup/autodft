"""conformer_diversity_window: keep the lowest conformer plus the N-1 most diverse within the window.

conformer_dedup_rmsd: either way, skip a conformer that is a heavy-atom copy of a kept one.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms
from sqlmodel import Session, select

from autodft.analysis.units import HARTREE_TO_KCAL
from autodft.engine import conformer_selection, state_machine
from autodft.models import ComputationHeader, ComputationTask, Molecule, MoleculeGeometry, MoleculeState, TaskStatus, TaskType
from tests.test_s0_seed import _expand


def _conformers(smiles: str, dihedral: tuple[int, int, int, int], angles: list[list[float]]) -> list[str]:
    """XYZ blocks of *smiles* with each listed set of angles applied to the dihedrals starting at *dihedral*."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    out = []
    for values in angles:
        conf = Chem.Conformer(mol.GetConformer())
        for k, angle in enumerate(values):
            i, j, l, m = (a + k for a in dihedral)
            rdMolTransforms.SetDihedralDeg(conf, i, j, l, m, angle)
        copy = Chem.Mol(mol)
        copy.RemoveAllConformers()
        copy.AddConformer(conf)
        out.append(Chem.MolToXYZBlock(copy))
    return out


# Hexane: all-anti, a near copy of it, one gauche, two gauche.
HEXANE = _conformers("CCCCCC", (0, 1, 2, 3), [[180, 180, 180], [179, 180, 181], [60, 180, 180], [60, 180, 60]])
# Ethylbenzene: the phenyl at 90 and at -90 is one conformer (a ring flip); 0 is another.
ETHYLBENZENE = _conformers("CCc1ccccc1", (0, 1, 2, 3), [[90], [-90], [0]])


def test_the_minimum_and_the_farthest_are_kept_not_the_near_copy():
    assert conformer_selection.diverse(HEXANE, [0.0, 0.1, 0.5, 1.0], 2, 3.0) == [0, 3]
    assert conformer_selection.diverse(HEXANE, [0.0, 0.1, 0.5, 1.0], 3, 3.0) == [0, 2, 3]


def test_a_ring_flip_is_not_diverse():
    assert conformer_selection.diverse(ETHYLBENZENE, [0.0, 0.1, 0.2], 2, 3.0) == [0, 2]


def test_only_the_window_is_considered():
    assert conformer_selection.diverse(HEXANE, [0.0, 0.1, 0.5, 4.0], 2, 3.0) == [0, 2]


def test_a_window_holding_n_or_fewer_keeps_them_all():
    assert conformer_selection.diverse(HEXANE, [0.0, 0.1, 5.0, 6.0], 3, 3.0) == [0, 1]
    assert conformer_selection.diverse(HEXANE, [0.0, 0.1, 0.5, 1.0], 10, 3.0) == [0, 1, 2, 3]


def test_the_minimum_is_kept_wherever_it_is_listed():
    assert conformer_selection.diverse(HEXANE, [1.0, 0.1, 0.5, 0.0], 2, 3.0) == [3, 0]


def test_n_below_one_keeps_none():
    assert conformer_selection.diverse(HEXANE, [0.0, 0.1, 0.5, 1.0], 0, 3.0) == []


def test_mismatched_geometries_are_not_comparable():
    assert conformer_selection.diverse([*HEXANE[:2], ETHYLBENZENE[0]], [0.0, 0.1, 0.2], 2, 3.0) is None


# --- Heavy-atom duplicates -----------------------------------------------------

def _goat(name: str) -> tuple[list[str], list[float]]:
    """A stored GOAT ensemble (tests/fixtures/conformers) and its energies in kcal/mol above the first."""
    lines = (Path(__file__).parent / "fixtures" / "conformers" / f"{name}.xyz").read_text().splitlines()
    n = int(lines[0]) + 2
    blocks = ["\n".join(lines[i:i + n]) + "\n" for i in range(0, len(lines), n)]
    eh = [float(b.splitlines()[1]) for b in blocks]
    return blocks, [(e - eh[0]) * HARTREE_TO_KCAL for e in eh]


# Methyl acrylate: s-cis, s-cis with the methyl rotated, s-trans.
ACRYLATE = _goat("methyl_acrylate")
# 2-Acetyl-1-methylpyrrole: one heavy-atom frame, the methyls rotated in the other two.
PYRROLE = _goat("acetyl_methylpyrrole")
FLOOR = conformer_selection.DUPLICATE_RMSD


def test_the_lowest_distinct_skip_a_methyl_rotamer():
    assert conformer_selection.distinct(*ACRYLATE, 3, FLOOR) == [0, 2]


def test_a_rigid_molecule_keeps_one():
    assert conformer_selection.distinct(*PYRROLE, 3, FLOOR) == [0]


def test_the_lowest_distinct_stop_at_n():
    assert conformer_selection.distinct(HEXANE, [0.0, 0.1, 0.5, 1.0], 2, FLOOR) == [0, 2]
    assert conformer_selection.distinct(HEXANE, [0.0, 0.1, 0.5, 1.0], 10, FLOOR) == [0, 2, 3]
    assert conformer_selection.distinct(HEXANE, [1.0, 0.1, 0.5, 0.0], 2, FLOOR) == [3, 1]


def test_a_window_holding_n_or_fewer_drops_copies():
    assert conformer_selection.diverse(*ACRYLATE, 3, 3.1, FLOOR) == [0, 2]
    assert conformer_selection.diverse(*PYRROLE, 3, 3.1, FLOOR) == [0]
    assert conformer_selection.diverse(HEXANE, [0.0, 0.1, 5.0, 6.0], 3, 3.0, FLOOR) == [0]
    assert conformer_selection.diverse(HEXANE, [0.0, 0.1, 0.5, 1.0], 10, 3.0, FLOOR) == [0, 2, 3]


def test_sampling_stops_when_only_copies_are_left():
    assert conformer_selection.diverse(*PYRROLE, 2, 3.1, FLOOR) == [0]
    assert conformer_selection.diverse(HEXANE, [0.0, 0.1, 0.5, 1.0], 2, 3.0, FLOOR) == [0, 3]


# Gauche-gauche twice: the copy at 0.2 kcal/mol lies a little nearer the minimum than the one at 1.0.
HEXANE_COPIES = _conformers("CCCCCC", (0, 1, 2, 3), [[180, 180, 180], [60, 180, 60], [60, 180, 180], [64, 180, 64]])


def test_sampling_keeps_the_lower_of_two_copies():
    assert conformer_selection.diverse(HEXANE_COPIES, [0.0, 0.2, 0.5, 1.0], 2, 3.0) == [0, 3]
    assert conformer_selection.diverse(HEXANE_COPIES, [0.0, 0.2, 0.5, 1.0], 2, 3.0, FLOOR) == [0, 1]
    assert conformer_selection.diverse(HEXANE_COPIES, [0.0, 0.2, 0.5, 1.0], 3, 3.0, FLOOR) == [0, 1, 2]


def test_groups_gather_copies_in_energy_order():
    xyzs, kcal = ACRYLATE
    assert conformer_selection.groups(xyzs, [0.0, 0.05, 0.62]) == [[0, 1]]
    assert conformer_selection.groups(xyzs, kcal) == []  # 0.85 kcal/mol apart
    assert conformer_selection.groups([xyzs[1], None, xyzs[0]], [0.05, 0.0, 0.0]) == [[2, 0]]
    assert conformer_selection.groups([xyzs[0], HEXANE[0], xyzs[1]], [0.0, 0.0, 0.0]) == [[0, 2]]


def test_a_chain_of_copies_is_one_group():
    # A-B and B-C are within 0.1 kcal/mol, A-C is not: single linkage still joins all three.
    xyzs, _ = ACRYLATE
    assert conformer_selection.groups([xyzs[0], xyzs[1], xyzs[0]], [0.0, 0.06, 0.12]) == [[0, 1, 2]]
    assert conformer_selection.groups([xyzs[0], xyzs[0], xyzs[1]], [0.12, 0.0, 0.06]) == [[1, 2, 0]]


def test_over_budget_gives_an_answer_needing_no_comparison():
    xyzs, _ = ACRYLATE
    assert conformer_selection.distinct(xyzs, [0.0, 0.05, 0.62], 3, FLOOR, budget=0.0) is None
    assert conformer_selection.groups(xyzs, [0.0, 0.05, 0.62], budget=0.0) is None
    # The window's N lowest, or all of a window holding no more than N.
    assert conformer_selection.diverse(HEXANE_COPIES, [0.0, 0.2, 0.5, 1.0], 2, 3.0, FLOOR, budget=0.0) == [0, 1]
    assert conformer_selection.diverse(HEXANE_COPIES, [0.0, 0.2, 0.5, 9.0], 3, 3.0, FLOOR, budget=0.0) == [0, 1, 2]


def _rotated(smiles: str, centre_smarts: str, extra: list[tuple[int, float]]) -> list[str]:
    """*smiles* embedded, a copy with one terminal group turned 120°, a jittered copy, then each (bond, angle) turn."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=3)
    AllChem.MMFFOptimizeMolecule(mol)
    a = mol.GetSubstructMatch(Chem.MolFromSmarts(centre_smarts))

    def turned(i, j, angle):
        conf = Chem.Conformer(mol.GetConformer())
        k = next(n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() != j)
        m = next(n.GetIdx() for n in mol.GetAtomWithIdx(j).GetNeighbors() if n.GetIdx() != i)
        rdMolTransforms.SetDihedralDeg(conf, k, i, j, m, rdMolTransforms.GetDihedralDeg(conf, k, i, j, m) + angle)
        return conf

    confs = [Chem.Conformer(mol.GetConformer()), turned(a[0], a[1], 120.0), Chem.Conformer(mol.GetConformer())]
    for p in range(mol.GetNumAtoms()):
        x = confs[2].GetAtomPosition(p)
        confs[2].SetAtomPosition(p, (x.x + 0.01 * (p % 3 - 1), x.y, x.z))
    confs += [turned(mol.GetBondWithIdx(b).GetBeginAtomIdx(), mol.GetBondWithIdx(b).GetEndAtomIdx(), angle)
              for b, angle in extra]
    out = []
    for conf in confs:
        copy = Chem.Mol(mol)
        copy.RemoveAllConformers()
        copy.AddConformer(conf)
        out.append(Chem.MolToXYZBlock(copy))
    return out


# 497,664 heavy-atom automorphisms; a tBu turned 120° is the same conformer.
TBU_PHENYL = "CC(C)(C)c1ccc(cc1)C(c1ccc(cc1)C(C)(C)C)(c1ccc(cc1)C(C)(C)C)c1ccc(cc1)C(C)(C)C"
# (CF3)3C-C(CF3)3: a CF3 turned 120° is the same conformer.
PERFLUORO = "FC(F)(F)C(C(F)(F)F)(C(F)(F)F)C(C(F)(F)F)(C(F)(F)F)C(F)(F)F"


@pytest.mark.parametrize("smiles, centre", [(TBU_PHENYL, "c-[CX4](-[CH3])(-[CH3])-[CH3]"),
                                            (PERFLUORO, "[CX4]-[CX4](F)(F)F")])
def test_symmetric_terminal_groups_are_settled_in_bounded_time(smiles, centre):
    import time

    xyzs = _rotated(smiles, centre, [])
    started = time.monotonic()
    assert conformer_selection.distinct(xyzs, [0.0, 0.1, 0.2], 3, FLOOR) == [0]
    assert conformer_selection.groups(xyzs, [0.0, 0.05, 0.08]) == [[0, 1, 2]]
    assert time.monotonic() - started < 20.0


def test_an_overrun_window_does_no_slow_comparison_instead():
    import time

    mol = Chem.MolFromSmiles(TBU_PHENYL)
    centre, aryl = mol.GetSubstructMatch(Chem.MolFromSmarts("[CX4](c)(c)(c)c"))[:2]
    bond = mol.GetBondBetweenAtoms(centre, aryl).GetIdx()
    xyzs = _rotated(TBU_PHENYL, "c-[CX4](-[CH3])(-[CH3])-[CH3]", [(bond, 40.0), (bond, 80.0), (bond, -40.0)])
    started = time.monotonic()
    assert conformer_selection.diverse(xyzs, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5], 3, 3.0, FLOOR, budget=0.0) == [0, 1, 2]
    assert time.monotonic() - started < 5.0


def test_single_alignments_are_match_limited(monkeypatch):
    from rdkit.Chem import rdMolAlign

    seen = []
    real_rms, real_transform = rdMolAlign.GetBestRMS, rdMolAlign.GetBestAlignmentTransform
    monkeypatch.setattr(rdMolAlign, "GetBestRMS", lambda *a, **k: seen.append(k) or real_rms(*a, **k))
    monkeypatch.setattr(rdMolAlign, "GetBestAlignmentTransform",
                        lambda *a, **k: seen.append(k) or real_transform(*a, **k))
    monkeypatch.setattr(conformer_selection, "MAX_CORE_MATCHES", 0)
    xyzs, _ = ACRYLATE
    conformer_selection.distinct(xyzs, [0.0, 0.05, 0.62], 3, FLOOR)  # no terminal sets: plain GetBestRMS
    conformer_selection.distinct(_rotated(PERFLUORO, "[CX4]-[CX4](F)(F)F", []), [0.0, 0.1, 0.2], 3, FLOOR)
    assert seen and all(k.get("maxMatches") == conformer_selection.MAX_MATCHES for k in seen)


def test_a_real_turn_of_a_symmetric_molecule_is_its_own_conformer():
    # Turning one aryl about its bond to the central carbon moves heavy atoms for real.
    mol = Chem.MolFromSmiles(TBU_PHENYL)
    centre, aryl = mol.GetSubstructMatch(Chem.MolFromSmarts("[CX4](c)(c)(c)c"))[:2]
    bond = mol.GetBondBetweenAtoms(centre, aryl).GetIdx()
    xyzs = _rotated(TBU_PHENYL, "c-[CX4](-[CH3])(-[CH3])-[CH3]", [(bond, 40.0)])
    assert conformer_selection.distinct(xyzs, [0.0, 0.1, 0.2, 0.3], 3, FLOOR) == [0, 3]




def test_one_candidate_or_one_slot_needs_no_comparison():
    unreadable = ["not xyz", "nor this"]
    assert conformer_selection.distinct(unreadable[:1], [0.0], 3, FLOOR) == [0]
    assert conformer_selection.distinct(unreadable, [0.5, 0.0], 1, FLOOR) == [1]
    assert conformer_selection.diverse(unreadable[:1], [0.0], 3, 3.0, FLOOR) == [0]
    assert conformer_selection.distinct(HEXANE, [0.0, 0.1, 0.5, 1.0], 0, FLOOR) == []


def test_mismatched_geometries_are_not_comparable_for_copies_either():
    assert conformer_selection.distinct([*HEXANE[:2], ETHYLBENZENE[0]], [0.0, 0.1, 0.2], 2, FLOOR) is None
    assert conformer_selection.diverse([*HEXANE[:2], ETHYLBENZENE[0]], [0.0, 0.1, 0.2], 3, 3.0, FLOOR) == [0, 1, 2]


# --- The confsearch follow-up --------------------------------------------------

def _search(session, smiles, xyzs, energies):
    """A finished S0 conformer search with these conformers."""
    header = ComputationHeader(header_text="!B3LYP Opt\n")
    session.add(header)
    mol = Molecule(smiles=smiles, project_name="nho/p")
    session.add(mol)
    session.commit()
    state = MoleculeState(molecule_id=mol.id, description="S0", multiplicity=1, charge=0, metadata_json="{}",
                          confsearch_header_id=header.id, optimization_header_id=header.id,
                          singlepoint_header_id=header.id)
    session.add(state)
    session.commit()
    task = ComputationTask(task_type=TaskType.confsearch, status=TaskStatus.successful,
                           state_id=state.id, header_id=header.id)
    session.add(task)
    session.commit()
    geoms = [MoleculeGeometry(state_id=state.id, xyz_data=x, energy=e, origin_task_id=task.id, label=f"conformer_{i}")
             for i, (x, e) in enumerate(zip(xyzs, energies))]
    session.add_all(geoms)
    session.commit()
    return task, state, geoms


@pytest.fixture()
def searched(session):
    """A finished S0 conformer search with the four hexane conformers."""
    return _search(session, "CCCCCC", HEXANE, [0.0, 0.1, 0.5, 1.0])


def _optimised(session, state):
    tasks = session.exec(select(ComputationTask).where(ComputationTask.state_id == state.id,
                                                       ComputationTask.task_type == TaskType.optimization)).all()
    return sorted(session.get(MoleculeGeometry, t.input_geometry_id).label for t in tasks)


def test_without_a_window_the_lowest_are_kept(session, searched):
    task, state, _ = searched
    state_machine._followup_confsearch(session, task, state, {"max_conformers_S0": 2})
    assert _optimised(session, state) == ["conformer_0", "conformer_1"]


def test_with_a_window_the_diverse_are_kept(session, searched):
    task, state, _ = searched
    state_machine._followup_confsearch(session, task, state, {"max_conformers_S0": 2, "conformer_diversity_window": 3.0})
    assert _optimised(session, state) == ["conformer_0", "conformer_3"]


def test_unreadable_conformers_fall_back_to_the_lowest(session, searched):
    task, state, geoms = searched
    geoms[2].xyz_data = ETHYLBENZENE[0]
    session.add(geoms[2])
    session.commit()
    state_machine._followup_confsearch(session, task, state, {"max_conformers_S0": 2, "conformer_diversity_window": 3.0})
    assert _optimised(session, state) == ["conformer_0", "conformer_1"]


DEDUP = {conformer_selection.DEDUP_RMSD: FLOOR}


@pytest.mark.parametrize("window", [{}, {"conformer_diversity_window": 3.1}])
@pytest.mark.parametrize("smiles, ensemble, kept", [
    ("C=CC(=O)OC", ACRYLATE, ["conformer_0", "conformer_2"]),
    ("CC(=O)c1cccn1C", PYRROLE, ["conformer_0"]),
])
def test_only_distinct_conformers_are_optimised(session, window, smiles, ensemble, kept):
    task, state, _ = _search(session, smiles, *ensemble)
    state_machine._followup_confsearch(session, task, state, {"max_conformers_S0": 3, **window, **DEDUP})
    assert _optimised(session, state) == kept


@pytest.mark.parametrize("window", [{}, {"conformer_diversity_window": 3.1}])
def test_a_state_without_the_key_keeps_every_copy(session, window):
    task, state, _ = _search(session, "CC(=O)c1cccn1C", *PYRROLE)
    state_machine._followup_confsearch(session, task, state, {"max_conformers_S0": 3, **window})
    assert _optimised(session, state) == ["conformer_0", "conformer_1", "conformer_2"]


def test_unreadable_conformers_fall_back_to_the_lowest_with_the_key(session, searched):
    task, state, geoms = searched
    geoms[2].xyz_data = ETHYLBENZENE[0]
    session.add(geoms[2])
    session.commit()
    state_machine._followup_confsearch(session, task, state, {"max_conformers_S0": 2, **DEDUP})
    assert _optimised(session, state) == ["conformer_0", "conformer_1"]


# --- Expansion and submission ----------------------------------------------------

def test_every_state_carries_the_window(engine, tmp_path, monkeypatch):
    _, metadata = _expand(engine, tmp_path, monkeypatch, conformer_diversity_window=3)
    assert {d: m["conformer_diversity_window"] for d, m in metadata.items()} == dict.fromkeys(metadata, 3.0)


def test_without_a_window_no_state_carries_one(engine, tmp_path, monkeypatch):
    _, metadata = _expand(engine, tmp_path, monkeypatch)
    assert all("conformer_diversity_window" not in m for m in metadata.values())


@pytest.mark.parametrize("window", [2.5, None])
def test_the_api_writes_the_window_only_when_set(session, window):
    from autodft.api.submission import SubmitRequest, new_entrypoint

    body = SubmitRequest(smiles="c1ccccc1", conformer_diversity_window=window)
    entry = new_entrypoint(body, "c1ccccc1", "nho/p", "nho", headers=("!GOAT XTB2\n", "!B3LYP OPT\n", "!B3LYP\n"))
    assert json.loads(entry.request_metadata).get("conformer_diversity_window") == window


@pytest.mark.parametrize("window", [0.0, -1.0, float("nan")])
def test_the_api_refuses_a_window_not_above_zero(window):
    from autodft.api.submission import SubmissionRefused, SubmitRequest, check_options

    with pytest.raises(SubmissionRefused) as exc:
        check_options(SubmitRequest(smiles="c1ccccc1", conformer_diversity_window=window), privileged=True)
    assert exc.value.status == 400 and "conformer_diversity_window" in exc.value.detail


@pytest.mark.parametrize("window", [2.5, None])
def test_the_cli_writes_the_window_only_when_set(window):
    from autodft.api.submission import new_entrypoint
    from autodft.cli.submit import default_options, submit_request

    body = submit_request(default_options(conformer_diversity_window=window), "p")
    entry = new_entrypoint(body, "CCO", "nho/p", "nho", headers=(None, "!a\n", "!b\n"))
    assert json.loads(entry.request_metadata).get("conformer_diversity_window") == window


@pytest.mark.parametrize("window", [0.0, -1.0, float("nan")])
def test_the_cli_refuses_a_window_not_above_zero(window):
    from autodft.api.submission import SubmissionRefused, check_options
    from autodft.cli.submit import default_options, submit_request

    with pytest.raises(SubmissionRefused):
        check_options(submit_request(default_options(conformer_diversity_window=window), "p"), privileged=True)


def test_every_state_carries_the_dedup_floor(engine, tmp_path, monkeypatch):
    _, metadata = _expand(engine, tmp_path, monkeypatch, **DEDUP)
    assert {d: m[conformer_selection.DEDUP_RMSD] for d, m in metadata.items()} == dict.fromkeys(metadata, FLOOR)


def test_an_entrypoint_without_the_floor_gives_states_none(engine, tmp_path, monkeypatch):
    _, metadata = _expand(engine, tmp_path, monkeypatch)
    assert all(conformer_selection.DEDUP_RMSD not in m for m in metadata.values())


def test_the_api_and_cli_write_the_floor():
    from autodft.api.submission import SubmitRequest, new_entrypoint
    from autodft.cli.submit import default_options, submit_request

    for body in (SubmitRequest(smiles="c1ccccc1"), submit_request(default_options(), "p")):
        entry = new_entrypoint(body, "c1ccccc1", "nho/p", "nho", headers=(None, "!a\n", "!b\n"))
        assert json.loads(entry.request_metadata)[conformer_selection.DEDUP_RMSD] == FLOOR


def test_the_floor_is_no_submission_option():
    from pydantic import ValidationError

    from autodft.api.submission import SubmitRequest

    with pytest.raises(ValidationError):
        SubmitRequest(smiles="c1ccccc1", conformer_dedup_rmsd=0.5)


@pytest.mark.parametrize("old", [True, False])
def test_extend_follows_the_s0_floor(engine, tmp_path, monkeypatch, old):
    from tests.test_esd_states import _expand as _process
    from tests.test_extend import _finish_s0, _queue

    with Session(engine) as session:
        _queue(session, **({} if old else DEDUP))
        _process(session, tmp_path, monkeypatch)
        _finish_s0(session, tmp_path)
        _queue(session, extend=True, request_ox=True, **DEDUP)
        _process(session, tmp_path, monkeypatch)
        floors = {s.description: json.loads(s.metadata_json).get(conformer_selection.DEDUP_RMSD)
                  for s in session.exec(select(MoleculeState)).all()}
    assert floors == dict.fromkeys(("S0", "ox"), None if old else FLOOR)
