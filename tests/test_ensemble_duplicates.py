"""Boltzmann averages weigh a conformer that re-found a lower one once, not twice."""

from __future__ import annotations

import pytest

from autodft.analysis.spectroscopy import Conformer, boltzmann_weights, ensemble
from autodft.analysis.units import HARTREE_TO_KCAL
from autodft.models import ComputationTask, TaskType
from tests.test_conformer_selection import ACRYLATE, HEXANE, PYRROLE

E0 = -306.0


def _conformer(index: int, kcal: float, xyz, g: int = 1) -> Conformer:
    opt = ComputationTask(id=index, task_type=TaskType.optimization, state_id=1, header_id=1)
    e = E0 + kcal / HARTREE_TO_KCAL
    return Conformer(index, opt, e_singlepoint=e, e_combined=e, degeneracy=g, xyz=xyz)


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


def test_without_energies_nothing_is_dropped():
    xyzs, _ = ACRYLATE
    pool = [Conformer(i, ComputationTask(id=i, task_type=TaskType.optimization, state_id=1, header_id=1), xyz=x)
            for i, x in ((1, xyzs[0]), (2, xyzs[1]))]
    out = ensemble([(c, "ok", {}) for c in pool], detail=True)
    assert out["weighting"] == "equal" and set(_weights(out)) == {1, 2}


def test_the_summary_counts_duplicates_without_listing_them():
    xyzs, _ = ACRYLATE
    out = ensemble([(_conformer(1, 0.0, xyzs[0]), "ok", {}), (_conformer(2, 0.0, xyzs[1]), "ok", {})], detail=False)
    assert out["duplicates"] == 1 and "duplicate_conformers" not in out
