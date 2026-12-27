"""submit.cmd copy-back: a failed copy keeps the scratch dir and is visible to the parser."""

from __future__ import annotations

import subprocess
from pathlib import Path

from autodft.qm.orca.input_generator import render_submit_script
from autodft.qm.orca.parser import COPY_BACK, OrcaParser


def _run(tmp_path: Path, block_output: bool) -> tuple[subprocess.CompletedProcess, Path, Path]:
    work, scratch = tmp_path / "job", tmp_path / "scratch"
    work.mkdir()
    scratch.mkdir()
    orca = tmp_path / "orca"
    orca.write_text("#!/bin/bash\necho 'FINAL SINGLE POINT ENERGY -1.0'\necho '****ORCA TERMINATED NORMALLY****'\n")
    orca.chmod(0o755)
    (work / "input.inp").write_text("! HF\n*xyzfile 0 1 input.xyz\n")
    (work / "input.xyz").write_text("1\n\nH 0 0 0\n")
    if block_output:
        (work / "output.out").mkdir()  # cp cannot replace a directory with the file
    script = work / "submit.cmd"
    script.write_text(render_submit_script(work, "j", 1, 1000, "1:00:00", "CPU",
                                           orca_path=str(orca), tmp_dir=str(scratch)))
    run = subprocess.run(["bash", str(script)], capture_output=True, text=True,
                         env={"PATH": "/usr/bin:/bin", "SLURM_JOB_ID": "7"})
    return run, work, scratch / "j.7"


def test_a_good_copy_removes_scratch(tmp_path):
    run, work, kept = _run(tmp_path, block_output=False)
    assert run.returncode == 0 and not kept.exists()
    assert OrcaParser().check_output(work, "singlepoint").success


def test_a_failed_copy_keeps_scratch_and_fails_as_copy_back(tmp_path):
    run, work, kept = _run(tmp_path, block_output=True)
    assert run.returncode != 0
    assert (kept / "output.out").is_file()
    assert "AUTODFT COPY-BACK FAILED" in run.stderr
    (work / "output.out").rmdir()
    (work / "output.out").write_text("partial output synced before the end\n")
    (work / "slurm-7.err").write_text(run.stderr)
    assert OrcaParser().check_output(work, "singlepoint").checks == {COPY_BACK: False}
