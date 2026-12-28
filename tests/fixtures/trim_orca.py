"""Trim an ORCA output to a fixture: drop sections no parser reads, keep every line one does.

Usage: python tests/fixtures/trim_orca.py SOURCE.out DEST.out

The fixtures in orca6/ and orca7/ are the same inputs run on ORCA 6.1.1 and 7.0.0
(/mnt/share/dft_calculations/orca7_probe and its fixtures_run/); the ts_* cases are the
transition-state stages (/mnt/share/dft_calculations/ts_research/fixtures_run/); closed_shell_spindens,
atom_opt and atom_freq are /mnt/share/dft_calculations/ts_research/atom_probe/orca*/{spin_h2o_keep,opt_Fm,
freq_Cl}. Trimming must not change
any parser's result; tests/test_orca_versions.py reads only the trimmed files.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

_RULE = re.compile(r"\s*[-=*]{5,}\s*")
# Sections dropped whole, by title.
_DROP = re.compile(
    r"^\*?\s*(TIMINGS|CARTESIAN COORDINATES \(A\.U\.\)|INTERNAL COORDINATES|SHARK INTEGRAL PACKAGE"
    r"|DFT GRID GENERATION|COSX GRID GENERATION|CPCM SOLVATION MODEL|ORCA PROPERTY INTEGRAL CALCULATIONS"
    r"|DISPERSION GRADIENT|CARTESIAN GRADIENT|ORCA GEOMETRY RELAXATION STEP|.*BASIS SET INFORMATION"
    r"|SCF SETTINGS|ORBITAL ENERGIES|MULLIKEN|LOEWDIN|MAYER|ORCA OPTIMIZATION COORDINATE SETUP"
    r"|SUGGESTED CITATIONS|ORCA SCF GRADIENT CALCULATION|SCF ITERATIONS|D-I-I-S|S-O-S-C-F"
    r"|\*\s+O\s+R\s+C\s+A\s+\*|\*+\s+(?:Alpha|Beta)\s+spin orbitals)"
)
# Lines kept wherever they are.
_KEEP = re.compile(
    r"FINAL SINGLE POINT ENERGY|N\(Total\)|DE\(CIS\)|E\(SOC CIS\)|Number of atoms|Program Version"
    r"|SCF CONVERGED|SCF NOT CONVERGED|not fully converged|TERMINATED NORMALLY|error termination"
    r"|Expectation value of <S\*\*2>|OPTIMIZATION RUN DONE|aborting the run|Unknown option|G F N 2"
    r"|stability|Stability|JOB NUMBER|ORCA ESD|rate constant|Choice of electric origin|ERROR|memory"
    r"|THE NEB OPTIMIZATION HAS CONVERGED|THE TS OPTIMIZATION HAS CONVERGED|PATH SUMMARY|<= CI|<= TS"
    r"|significant imaginary|imaginary mode|intermediate|IRC|HURRAY",
)
_CYCLE = "GEOMETRY OPTIMIZATION CYCLE"


def _titles(lines: list[str]) -> list[int]:
    """Indices of section titles: a text line between two rule lines."""
    return [i for i in range(1, len(lines) - 1)
            if lines[i].strip() and _RULE.fullmatch(lines[i - 1]) and _RULE.fullmatch(lines[i + 1])]


def trim(text: str) -> str:
    lines = text.splitlines()
    drop = [False] * len(lines)
    titles = _titles(lines)
    for k, i in enumerate(titles):
        if _DROP.match(lines[i].strip()):
            end = titles[k + 1] - 1 if k + 1 < len(titles) else len(lines)
            for j in range(i - 1, end):
                drop[j] = True
    cycles = [i for i, line in enumerate(lines) if _CYCLE in line]
    if len(cycles) > 2:
        # Every optimisation cycle but the first (parse_absorption reads the first table) and the last.
        for j in range(cycles[1] - 1, cycles[-1] - 1):
            drop[j] = True
    out: list[str] = []
    skipped = 0
    for line, gone in zip(lines, drop):
        if gone and not _KEEP.search(line):
            skipped += 1
            continue
        if skipped:
            out.append(f"[fixture: {skipped} lines trimmed]")
            skipped = 0
        out.append(line)
    if skipped:
        out.append(f"[fixture: {skipped} lines trimmed]")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    source, dest = map(Path, sys.argv[1:3])
    dest.write_text(trim(source.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")
