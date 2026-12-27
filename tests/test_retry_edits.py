"""Retry strategies: block edits, memory detection and NBO memory."""

from __future__ import annotations

from autodft.qm.orca.parser import NBO_RESULTS
from autodft.qm.orca.retry import (
    FailureInfo, IncreaseMaxIter, IncreaseNBOMemory, IncreaseResources, RecoverSinglepointSCF, TightenConvergence,
    apply_retry_strategies,
)

XYZ = "*xyzfile 0 1 input.xyz\n"
SUBMIT = "#SBATCH --ntasks-per-node=8\n#SBATCH --mem=16400\n#SBATCH --time=1-00:00:00\n"


def _failure(checks, path="", attempt=2) -> FailureInfo:
    return FailureInfo(fail_reason=str(checks), previous_job_path=str(path), attempt=attempt)


class TestMemoryInTheTail:
    def test_an_early_memory_warning_is_no_memory_failure(self, tmp_path):
        early = "Warning: not enough memory for the fast integrals; using disk\n"
        (tmp_path / "output.out").write_text(early + "SCF ITERATION\n" * 300 + "aborted\n")
        failure = _failure(["Termination"], tmp_path)
        assert not IncreaseResources.is_memory_failure(failure)
        _, sub = IncreaseResources(nprocs=24, time_limit="4-00:00:00").modify(
            "!B3LYP\n%maxcore 2000\n%pal nprocs 8 end\n" + XYZ, SUBMIT, failure)
        assert "--time=4-00:00:00" in sub and "--ntasks-per-node=24" in sub

    def test_a_memory_error_at_the_end_is_one(self, tmp_path):
        (tmp_path / "output.out").write_text("SCF ITERATION\n" * 300 + "ORCA: not enough memory\n")
        assert IncreaseResources.is_memory_failure(_failure(["Termination"], tmp_path))


class TestGeomBlock:
    def test_maxiter_in_a_differently_cased_block_is_raised_in_place(self):
        inp = "!B3LYP Opt\n%Geom\n  maxiter 50\nend\n" + XYZ
        out, _ = IncreaseMaxIter(max_iter=1000).modify(inp, "", _failure(["Optimization Convergence"]))
        assert out.lower().count("%geom") == 1 and out.lower().count("maxiter") == 1
        assert "maxiter 1000" in out

    def test_a_constraints_subblock_keeps_its_end(self):
        inp = "!B3LYP Opt\n%geom\n  Constraints\n    {B 0 1 C}\n  end\n  MaxIter 50\nend\n" + XYZ
        out, _ = IncreaseMaxIter(max_iter=1000).modify(inp, "", _failure(["Optimization Convergence"]))
        assert out == inp.replace("MaxIter 50", "MaxIter 1000")
        out, _ = TightenConvergence().modify(inp, "", _failure(["Imaginary Frequencies"]))
        assert out.count("Convergence tight") == 1 and "{B 0 1 C}\n  end\n  MaxIter 50\nend" in out

    def test_a_larger_maxiter_is_kept(self):
        inp = "!B3LYP Opt\n%geom MaxIter 5000 end\n" + XYZ
        out, _ = IncreaseMaxIter(max_iter=1000).modify(inp, "", _failure(["Optimization Convergence"]))
        assert out == inp


def test_scf_recovery_keeps_a_larger_maxiter():
    inp = "!B3LYP def2-SVP\n%scf\n  MaxIter 1500\nend\n" + XYZ
    out, _ = RecoverSinglepointSCF().modify(inp, "", _failure(["SCF Convergence"]))
    assert "MaxIter 500" not in out and out.count("MaxIter 1500") == 2


class TestNBOMemory:
    KEYLIST = '%nbo\n  NBOKEYLIST = "$NBO BNDIDX ARCHIVE $END"\nend\n'

    def test_memory_is_set_then_doubled(self):
        inp = "!B3LYP NBO\n" + self.KEYLIST + XYZ
        once, _ = IncreaseNBOMemory().modify(inp, SUBMIT, _failure([NBO_RESULTS]))
        assert 'NBOKEYLIST = "$NBO MEMORY=6gb BNDIDX ARCHIVE $END"' in once
        twice, _ = IncreaseNBOMemory().modify(once, "#SBATCH --mem=64000\n", _failure([NBO_RESULTS]))
        assert "MEMORY=12gb BNDIDX ARCHIVE" in twice and twice.count("MEMORY=") == 1

    def test_without_a_keylist_a_block_is_added(self):
        out, _ = IncreaseNBOMemory().modify("!B3LYP NBO\n" + XYZ, SUBMIT, _failure([NBO_RESULTS]))
        assert '"$NBO MEMORY=6gb ARCHIVE $END"' in out and out.index("%nbo") < out.index("*xyzfile")

    def test_capped_at_half_the_job_memory(self):
        inp = "!B3LYP NBO\n" + self.KEYLIST.replace("BNDIDX", "MEMORY=4gb BNDIDX") + XYZ
        assert IncreaseNBOMemory().modify(inp, "#SBATCH --mem=8200\n", _failure([NBO_RESULTS]))[0] == inp

    def test_a_memory_in_another_unit_is_replaced(self):
        for user, gb in (("MEMORY=1mb", 6), ("memory=500MB MEMORY=2GB", 4), ("MEMORY=268435456", 4)):
            inp = "!B3LYP NBO\n" + self.KEYLIST.replace("BNDIDX", f"{user} BNDIDX") + XYZ
            out, _ = IncreaseNBOMemory().modify(inp, "#SBATCH --mem=64000\n", _failure([NBO_RESULTS]))
            assert f'"$NBO MEMORY={gb}gb BNDIDX ARCHIVE $END"' in out, user

    def test_a_larger_memory_in_mb_is_kept(self):
        inp = "!B3LYP NBO\n" + self.KEYLIST.replace("BNDIDX", "MEMORY=40000mb BNDIDX") + XYZ
        assert IncreaseNBOMemory().modify(inp, "#SBATCH --mem=64000\n", _failure([NBO_RESULTS]))[0] == inp

    def test_the_replay_escalates_once_per_failure(self):
        inp = "!B3LYP NBO\n" + self.KEYLIST + XYZ
        for failures, gb in ((1, 6), (2, 12)):
            out = inp
            for _ in range(failures):
                out, _ = apply_retry_strategies("singlepoint", _failure([NBO_RESULTS]), out, "#SBATCH --mem=64000\n")
            assert f"MEMORY={gb}gb" in out
