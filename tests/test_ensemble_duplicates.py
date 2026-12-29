"""Boltzmann averages weigh a conformer that re-found a lower one once, not twice."""

from __future__ import annotations

import pytest

from autodft.analysis.spectroscopy import Conformer, boltzmann_weights, ensemble
from autodft.analysis.units import HARTREE_TO_KCAL
from autodft.models import ComputationTask, TaskType
from tests.test_conformer_selection import ACRYLATE, HEXANE, PYRROLE

E0 = -306.0


def _conformer(index: int, kcal: float, xyz, g: int = 1, g_kcal: float = None) -> Conformer:
    """E_sp at *kcal*, G at *g_kcal* (default the same)."""
    opt = ComputationTask(id=index, task_type=TaskType.optimization, state_id=1, header_id=1)
    e = E0 + kcal / HARTREE_TO_KCAL
    g_e = E0 + (kcal if g_kcal is None else g_kcal) / HARTREE_TO_KCAL
    return Conformer(index, opt, e_singlepoint=e, e_combined=g_e, degeneracy=g, xyz=xyz)


def _weights(out: dict) -> dict:
    return {c["conformer_index"]: c["weight"] for c in out["conformers"]}


def test_a_methyl_rotamer_copy_is_weighed_once():
    xyzs, _ = ACRYLATE
    # s-cis, s-cis again (its rotated methyl relaxed back), s-trans.
    pool = [_conformer(1, 0.0, xyzs[0], g=2), _conformer(2, 0.05, xyzs[1], g=3), _conformer(3, 0.62, xyzs[2])]
    out = ensemble([(c, "ok", {}) for c in pool], detail=True)
    # The group carries its largest g (3); conformer 1's energy and data stand for it.
    two = boltzmann_weights([E0, E0 + 0.62 / HARTREE_TO_KCAL], degeneracies=[3, 1])
    assert _weights(out) == {1: pytest.approx(two[0]), 3: pytest.approx(two[1])}
    assert [c["degeneracy"] for c in out["conformers"]] == [3, 1]
    assert out["count"] == 2 and out["duplicates"] == 1
    assert out["duplicate_conformers"] == [{"conformer_index": 2, "opt_task_id": 2, "of": 1}]


def test_a_merged_group_weighs_with_its_largest_degeneracy():
    xyzs, _ = ACRYLATE
    # GOAT's g=754 conformer ended a hair above a g=1 copy of it.
    pool = [_conformer(1, 0.024, xyzs[0], g=754), _conformer(2, 0.0, xyzs[1], g=1), _conformer(3, 0.62, xyzs[2])]
    out = ensemble([(c, "ok", {}) for c in pool], detail=True)
    two = boltzmann_weights([E0, E0 + 0.62 / HARTREE_TO_KCAL], degeneracies=[754, 1])
    assert _weights(out) == {2: pytest.approx(two[0]), 3: pytest.approx(two[1])}
    assert out["duplicate_conformers"] == [{"conformer_index": 1, "opt_task_id": 1, "of": 2}]


def test_the_lower_copy_stands_whatever_the_order():
    xyzs, _ = ACRYLATE
    pool = [_conformer(1, 0.05, xyzs[1]), _conformer(2, 0.0, xyzs[0]), _conformer(3, 0.62, xyzs[2])]
    assert set(_weights(ensemble([(c, "ok", {}) for c in pool], detail=True))) == {2, 3}


def test_a_copy_further_off_in_energy_is_its_own_conformer():
    xyzs, _ = ACRYLATE
    pool = [_conformer(1, 0.0, xyzs[0]), _conformer(2, 0.2, xyzs[1])]
    out = ensemble([(c, "ok", {}) for c in pool], detail=True)
    assert set(_weights(out)) == {1, 2} and out["duplicates"] == 0


def test_a_rigid_molecule_averages_as_before():
    xyzs, _ = PYRROLE
    out = ensemble([(_conformer(1, 0.0, xyzs[0]), "ok", {})], detail=True)
    assert _weights(out) == {1: pytest.approx(1.0)} and out["duplicates"] == 0
    copies = ensemble([(_conformer(i + 1, 0.01 * i, x), "ok", {}) for i, x in enumerate(xyzs)], detail=True)
    assert _weights(copies) == {1: pytest.approx(1.0)} and copies["duplicates"] == 2


@pytest.mark.parametrize("xyz", [None, "not xyz", HEXANE[0]])
def test_an_unreadable_or_foreign_geometry_is_kept(xyz):
    xyzs, _ = ACRYLATE
    pool = [_conformer(1, 0.0, xyzs[0]), _conformer(2, 0.01, xyz), _conformer(3, 0.02, xyzs[1])]
    out = ensemble([(c, "ok", {}) for c in pool], detail=True)
    assert set(_weights(out)) == {1, 2}


def test_copies_are_grouped_on_e_sp_and_weighed_on_g():
    xyzs, _ = ACRYLATE
    # G of the copy is 0.3 kcal/mol off (soft modes), E_sp 0.02: one conformer, the lower G stands for it.
    pool = [_conformer(1, 0.02, xyzs[0], g_kcal=0.3), _conformer(2, 0.0, xyzs[1], g_kcal=0.0),
            _conformer(3, 0.62, xyzs[2])]
    out = ensemble([(c, "ok", {}) for c in pool], detail=True)
    assert set(_weights(out)) == {2, 3}
    assert out["duplicate_conformers"] == [{"conformer_index": 1, "opt_task_id": 1, "of": 2}]


def test_e_sp_apart_keeps_both_whatever_g_says():
    xyzs, _ = ACRYLATE
    pool = [_conformer(1, 0.0, xyzs[0], g_kcal=0.0), _conformer(2, 0.3, xyzs[1], g_kcal=0.01)]
    assert set(_weights(ensemble([(c, "ok", {}) for c in pool], detail=True))) == {1, 2}


def test_without_a_singlepoint_the_optimisation_energy_groups():
    xyzs, _ = ACRYLATE
    pool = [Conformer(i, ComputationTask(id=i, task_type=TaskType.optimization, state_id=1, header_id=1),
                      e_opt=E0 + k / HARTREE_TO_KCAL, xyz=x) for i, k, x in ((1, 0.0, xyzs[0]), (2, 0.05, xyzs[1]))]
    out = ensemble([(c, "ok", {}) for c in pool], detail=True)
    assert out["weighting"] == "equal" and set(_weights(out)) == {1} and out["duplicates"] == 1


def test_a_chain_of_copies_weighs_once():
    xyzs, _ = ACRYLATE
    pool = [_conformer(1, 0.0, xyzs[0]), _conformer(2, 0.06, xyzs[1]), _conformer(3, 0.12, xyzs[0])]
    out = ensemble([(c, "ok", {}) for c in pool], detail=True)
    assert set(_weights(out)) == {1} and out["duplicates"] == 2


def test_the_merge_is_worked_out_once_per_ensemble():
    from autodft.analysis import spectroscopy

    xyzs, _ = ACRYLATE
    pool = [_conformer(1, 0.0, xyzs[0]), _conformer(2, 0.05, xyzs[1]), _conformer(3, 0.62, xyzs[2])]
    spectroscopy._merged.cache_clear()
    for _ in range(4):  # UV/Vis, IR, NMR, NBO
        ensemble([(c, "ok", {}) for c in pool], detail=True)
    assert spectroscopy._merged.cache_info().misses == 1


def test_an_overrun_grouping_is_not_remembered(monkeypatch):
    from autodft.analysis import spectroscopy
    from autodft.engine import conformer_selection

    xyzs, _ = ACRYLATE
    pool = [_conformer(1, 0.0, xyzs[0]), _conformer(2, 0.05, xyzs[1])]
    spectroscopy._merged.cache_clear()
    real = conformer_selection.groups
    monkeypatch.setattr(conformer_selection, "groups", lambda *a, **k: None)
    assert ensemble([(c, "ok", {}) for c in pool], detail=True)["duplicates"] == 0
    monkeypatch.setattr(conformer_selection, "groups", real)
    assert ensemble([(c, "ok", {}) for c in pool], detail=True)["duplicates"] == 1


def test_without_energies_nothing_is_dropped():
    xyzs, _ = ACRYLATE
    pool = [Conformer(i, ComputationTask(id=i, task_type=TaskType.optimization, state_id=1, header_id=1), xyz=x)
            for i, x in ((1, xyzs[0]), (2, xyzs[1]))]
    out = ensemble([(c, "ok", {}) for c in pool], detail=True)
    assert out["weighting"] == "equal" and set(_weights(out)) == {1, 2}


def test_the_summary_lists_duplicates_too():
    xyzs, _ = ACRYLATE
    out = ensemble([(_conformer(1, 0.0, xyzs[0]), "ok", {}), (_conformer(2, 0.0, xyzs[1]), "ok", {})], detail=False)
    assert out["duplicates"] == 1 and out["duplicate_conformers"] == [{"conformer_index": 2, "opt_task_id": 2, "of": 1}]
