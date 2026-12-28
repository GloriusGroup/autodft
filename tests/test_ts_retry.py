"""Retry ladders of the transition-state jobs, and the imaginary-mode strategies kept off them."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from autodft.qm.orca import blocks
from autodft.qm.orca.parser import OrcaParser
from autodft.qm.orca.retry import (
    FailureInfo, IncreaseMaxIter, NebLadder, OptTsLadder, PerturbImaginaryMode, RecoverSinglepointSCF,
    TightenConvergence, TightenTsOpt, apply_retry_strategies, build_strategies,
)
from autodft.qm.orca.ts_parser import (
    IRC_ENDPOINTS, NEB_CONVERGENCE, NEB_FLAT, NEB_INTERMEDIATE, TS_MODE, TS_MODE_SOFT,
)

FIXTURES = Path(__file__).parent / "fixtures" / "orca7"
NEB = (FIXTURES / "ts_neb" / "input.inp").read_text()
OPT = (FIXTURES / "ts_opt" / "input.inp").read_text()
OPT_VERYTIGHT = (FIXTURES / "ts_opt_verytight" / "input.inp").read_text()
TS_TYPES = ("ts_endpoints", "ts_neb", "ts_opt", "ts_irc", "ts_confsearch", "ts_singlepoint")
NON_TS_TYPES = ("optimization", "singlepoint", "confsearch", "optimization_excited")


def _failure(checks, path="", attempt=2) -> FailureInfo:
    return FailureInfo(fail_reason=str(list(checks)), previous_job_path=str(path), attempt=attempt)


def _failed_job(tmp_path, case="ts_opt") -> Path:
    job = tmp_path / case
    shutil.copytree(FIXTURES / case, job)
    return job


def _chain(task_type, failures, text):
    """The replay of the state machine: every prior failure over the regenerated input."""
    for failure in failures:
        text, _ = apply_retry_strategies(task_type, failure, text, "", strategies=build_strategies())
    return text


class TestNebLadder:
    @pytest.mark.parametrize("check", [NEB_CONVERGENCE, TS_MODE])
    def test_applies_to_a_failed_neb(self, check):
        assert NebLadder().applies(_failure([check]), "ts_neb")

    @pytest.mark.parametrize("task_type", [*NON_TS_TYPES, "ts_opt", "ts_irc", "ts_endpoints"])
    def test_never_for_other_types(self, task_type):
        assert not NebLadder().applies(_failure([NEB_CONVERGENCE, TS_MODE]), task_type)

    def test_never_for_a_found_intermediate(self):
        assert not NebLadder().applies(_failure([NEB_INTERMEDIATE]), "ts_neb")
        assert not NebLadder().applies(_failure([NEB_CONVERGENCE, NEB_INTERMEDIATE]), "ts_neb")

    def test_never_for_a_flat_path(self):
        assert not NebLadder().applies(_failure([TS_MODE, NEB_FLAT]), "ts_neb")

    def test_attempt_2_more_images_with_reparametrisation(self):
        out, _ = NebLadder().modify(NEB, "", _failure([NEB_CONVERGENCE]))
        assert blocks.block_values(out, "neb", "NImages") == ["16"]
        assert blocks.block_values(out, "neb", "Reparam") == ["3"]
        assert blocks.block_values(out, "neb", "Interpolation") == ["IDPP"]
        assert out.count("%neb") == 1 and 'Product "product.xyz"' in out and out.endswith("*xyzfile 0 1 input.xyz\n")

    def test_attempt_3_more_images_still(self):
        out, _ = NebLadder().modify(NEB, "", _failure([TS_MODE], attempt=3))
        assert blocks.block_values(out, "neb", "NImages") == ["24"]
        assert blocks.block_values(out, "neb", "Reparam") == ["3"]
        assert blocks.block_values(out, "neb", "Interpolation") == ["IDPP"]

    def test_more_images_are_kept(self):
        out, _ = NebLadder().modify(NEB.replace("NImages 12", "NImages 24"), "", _failure([TS_MODE]))
        assert blocks.block_values(out, "neb", "NImages") == ["24"]

    def test_idempotent_on_replay(self):
        once = _chain("ts_neb", [_failure([NEB_CONVERGENCE], attempt=3)], NEB)
        twice = _chain("ts_neb", [_failure([NEB_CONVERGENCE], attempt=3), _failure([TS_MODE], attempt=3)], NEB)
        assert once == twice
        assert blocks.block_values(twice, "neb", "NImages") == ["24"]


class TestOptTsLadder:
    @pytest.mark.parametrize("check", [TS_MODE, "Optimization Convergence"])
    def test_applies_to_a_failed_optts(self, check):
        assert OptTsLadder().applies(_failure([check]), "ts_opt")

    @pytest.mark.parametrize("task_type", [*NON_TS_TYPES, "ts_neb", "ts_irc", "ts_endpoints"])
    def test_never_for_other_types(self, task_type):
        assert not OptTsLadder().applies(_failure([TS_MODE, "Optimization Convergence"]), task_type)

    def test_attempt_2_recalc_hess_only(self, tmp_path):
        out, _ = OptTsLadder().modify(OPT, "", _failure([TS_MODE], _failed_job(tmp_path)))
        assert blocks.block_values(out, "geom", "Recalc_Hess") == ["5"]
        assert not blocks.block_values(out, "geom", "TS_Mode")

    def test_attempt_3_also_ts_mode_on_the_mode_bond(self, tmp_path):
        job = _failed_job(tmp_path)
        assert json.loads((job / "ts.json").read_text())["mode_bond"] == [0, 2]
        out, _ = OptTsLadder().modify(OPT, "", _failure([TS_MODE], job, attempt=3))
        assert "  TS_Mode {B 0 2} end\n" in out
        # Composes with the job's own %geom keys, in one block.
        assert out.count("%geom") == 1
        assert blocks.block_values(out, "geom", "Recalc_Hess") == ["5"]
        assert "  TS_Active_Atoms { 0 1 2 } end\n" in out and "  MaxIter 150\nend\n" in out
        assert out.endswith("*xyzfile 0 1 input.xyz\n")

    def test_idempotent_on_replay(self, tmp_path):
        job = _failed_job(tmp_path)
        once = _chain("ts_opt", [_failure([TS_MODE], job, attempt=3)], OPT)
        twice = _chain("ts_opt", [_failure([TS_MODE], job, attempt=3), _failure([TS_MODE], job, attempt=3)], OPT)
        assert once == twice and once.count("TS_Mode") == 1 and once.count("Recalc_Hess") == 1

    def test_a_more_frequent_recalc_is_kept(self, tmp_path):
        inp = OPT.replace("  MaxIter 150\n", "  MaxIter 150\n  Recalc_Hess 2\n")
        out, _ = OptTsLadder().modify(inp, "", _failure([TS_MODE], _failed_job(tmp_path)))
        assert blocks.block_values(out, "geom", "Recalc_Hess") == ["2"]

    @pytest.mark.parametrize("gate", [None, {"mode_bond": None}, {"mode_bond": [0]}, ["broken"]])
    def test_no_mode_bond_no_ts_mode(self, tmp_path, gate):
        job = _failed_job(tmp_path)
        (job / "ts.json").unlink()
        if gate is not None:
            (job / "ts.json").write_text(json.dumps(gate))
        out, _ = OptTsLadder().modify(OPT, "", _failure([TS_MODE], job, attempt=3))
        assert not blocks.block_values(out, "geom", "TS_Mode")
        assert blocks.block_values(out, "geom", "Recalc_Hess") == ["5"]

    def test_no_job_path_reads_no_ts_json(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "ts.json").write_text(json.dumps({"mode_bond": [3, 4]}))
        out, _ = OptTsLadder().modify(OPT, "", _failure([TS_MODE], "", attempt=3))
        assert "TS_Mode" not in out

    def test_increase_maxiter_still_raises_maxiter(self):
        # Accepted: an unconverged OptTS gets the configured MaxIter on top of the ladder.
        assert IncreaseMaxIter().applies(_failure(["Optimization Convergence"]), "ts_opt")
        out = _chain("ts_opt", [_failure(["Optimization Convergence"])], OPT)
        assert blocks.block_values(out, "geom", "MaxIter") == ["1000"]
        assert blocks.block_values(out, "geom", "Recalc_Hess") == ["5"]


class TestTightenTsOpt:
    def test_soft_mode_gets_tight_convergence(self):
        assert TightenTsOpt().applies(_failure([TS_MODE_SOFT]), "ts_opt")
        out, _ = TightenTsOpt().modify(OPT, "", _failure([TS_MODE_SOFT]))
        assert blocks.block_values(out, "geom", "Convergence") == ["Tight"] and out.count("%geom") == 1

    @pytest.mark.parametrize("level", ["Tight", "VeryTight", "Extreme"])
    def test_never_lowers_a_tighter_one(self, level):
        inp = OPT.replace("  MaxIter 150\n", f"  MaxIter 150\n  Convergence {level}\n")
        out, _ = TightenTsOpt().modify(inp, "", _failure([TS_MODE_SOFT]))
        assert out == inp

    def test_a_loose_one_is_raised(self):
        inp = OPT.replace("  MaxIter 150\n", "  MaxIter 150\n  Convergence Loose\n")
        out, _ = TightenTsOpt().modify(inp, "", _failure([TS_MODE_SOFT]))
        assert blocks.block_values(out, "geom", "Convergence") == ["Tight"]

    def test_verytightopt_is_kept(self):
        out, _ = TightenTsOpt().modify(OPT_VERYTIGHT, "", _failure([TS_MODE_SOFT]))
        assert out == OPT_VERYTIGHT

    @pytest.mark.parametrize("task_type", [*NON_TS_TYPES, "ts_neb", "ts_irc"])
    def test_only_for_ts_opt(self, task_type):
        assert not TightenTsOpt().applies(_failure([TS_MODE_SOFT]), task_type)

    def test_idempotent_on_replay(self):
        failures = [_failure([TS_MODE_SOFT], attempt=3)] * 2
        assert _chain("ts_opt", failures, OPT) == _chain("ts_opt", failures[:1], OPT)


class TestImaginaryStrategiesKeepOffTs:
    @pytest.mark.parametrize("case,task_type", [("ts_neb", "ts_neb"), ("ts_opt", "ts_opt"), ("ts_irc", "ts_irc")])
    def test_ts_jobs_never_report_a_failed_imaginary_check(self, tmp_path, case, task_type):
        result = OrcaParser().check_output(_failed_job(tmp_path, case), task_type)
        assert result.checks.get("Imaginary Frequencies", True) is True
        if task_type != "ts_irc":
            assert "Imaginary Frequencies" not in result.checks

    @pytest.mark.parametrize("task_type", TS_TYPES)
    @pytest.mark.parametrize("attempt", [2, 3])
    def test_never_apply_to_a_ts_failure(self, task_type, attempt):
        failure = _failure(["Imaginary Frequencies", TS_MODE, TS_MODE_SOFT, NEB_CONVERGENCE, IRC_ENDPOINTS],
                           attempt=attempt)
        assert not TightenConvergence().applies(failure, task_type)
        assert not PerturbImaginaryMode().applies(failure, task_type)

    @pytest.mark.parametrize("task_type", NON_TS_TYPES)
    def test_still_apply_elsewhere(self, task_type):
        failure = _failure(["Imaginary Frequencies"], attempt=3)
        assert TightenConvergence().applies(failure, task_type)
        assert PerturbImaginaryMode().applies(failure, task_type)

    @pytest.mark.parametrize("task_type", NON_TS_TYPES)
    def test_ts_checks_change_nothing_elsewhere(self, task_type):
        inp = "!B3LYP Opt Freq\n%neb\n  NImages 8\nend\n%geom\n  MaxIter 50\nend\n*xyzfile 0 1 input.xyz\n"
        failures = [_failure([NEB_CONVERGENCE, TS_MODE, TS_MODE_SOFT], attempt=3)]
        assert _chain(task_type, failures, inp) == inp


@pytest.mark.parametrize("task_type", ["singlepoint", "ts_singlepoint"])
def test_a_singlepoint_scf_failure_gets_scf_recovery(task_type):
    names = [type(s).__name__ for s in build_strategies()
             if s.applies(_failure(["SCF Convergence"]), task_type)]
    assert names == ["RecoverSinglepointSCF"]
    assert not RecoverSinglepointSCF().applies(_failure(["SCF Convergence"]), "ts_opt")


def test_methods_page_describes_each_ladder():
    retry = {type(s).__name__: s.describe() for s in build_strategies()}
    assert "NImages 16" in retry["NebLadder"] and "Reparam 3" in retry["NebLadder"]
    assert "NImages 24" in retry["NebLadder"]
    assert "Recalc_Hess 5" in retry["OptTsLadder"] and "TS_Mode" in retry["OptTsLadder"]
    assert "Convergence Tight" in retry["TightenTsOpt"]
    names = list(retry)
    assert names.index("PerturbImaginaryMode") < names.index("NebLadder") < names.index("OptTsLadder") \
        < names.index("TightenTsOpt") < names.index("RecoverSinglepointSCF")
